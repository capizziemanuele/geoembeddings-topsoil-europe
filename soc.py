import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg


# Data

def load_data():
    """Join LUCAS 2018, the Earth Engine export and Trends.Earth by POINTID.

    Steps:
      1. keep LUCAS samples taken at 0-20 cm           -> 18,744
      2. keep points present in the Earth Engine export -> 18,492
      3. drop OC values that are not numbers            -> 18,462
         (31 are '< LOD' and 2 are '<0.0' in the raw file; 30 of them
         are among the matched points)
    """
    lucas = pd.read_csv(cfg.DATA_DIR / "LUCAS-SOIL-2018.csv", low_memory=False)
    gee = pd.read_csv(cfg.DATA_DIR / "AEF_LUCAS_all_2018.csv", low_memory=False)
    trends = pd.read_csv(cfg.DATA_DIR / "TrendsEarth_SDG1531_LUCAS_points.csv")

    lucas = lucas[lucas["Depth"] == "0-20 cm"]
    keep = ["POINTID", "OC", "N", "pH_H2O", "NUTS_0", "NUTS_2",
            "TH_LAT", "TH_LONG", "Elev", "LC0_Desc"]
    predictors = cfg.EMBEDDINGS + cfg.SPECTRAL + cfg.SOILGRIDS
    # validate: each POINTID must appear once in both tables, or pandas stops here
    df = lucas[keep].merge(gee[["POINTID"] + predictors], on="POINTID", how="inner",
                           validate="one_to_one")

    sdg = ["STATUS_2023", "LPD_2008_2023", "LC_DEGRADATION_2015_2023", "SOC_PCT_CHANGE_2015_2023"]
    df = df.merge(trends[["POINTID"] + sdg], on="POINTID", how="left", validate="one_to_one")

    for col in ["OC", "N", "pH_H2O", "Elev"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["OC"]).reset_index(drop=True).copy()

    # Targets. OC is in g/kg and strongly skewed, so models use log(OC + 1).
    df["logOC"] = np.log1p(df["OC"])
    df["logN"] = np.log1p(df["N"])

    # SoilGrids stores SOC in dg/kg: divide by 10 to get g/kg, like LUCAS.
    df["SG_SOC_gkg"] = df["SG_SOC"] / 10
    df["logSG_SOC"] = np.log1p(df["SG_SOC_gkg"])

    df["country"] = df["NUTS_0"].map(cfg.COUNTRY_NAMES)
    return df


# Models

def ridge():
    """Standardise, then ridge regression with the penalty tuned by inner CV."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=cfg.ALPHAS, cv=5))


def pca_ridge():
    """Ridge on the first 11 principal components of the standardised predictors.

    With the embeddings, this gives a model with as many inputs as the spectral
    indices. Inside cross_validate the components are fitted on the training
    part of each fold only.
    """
    return make_pipeline(StandardScaler(),
                         PCA(n_components=cfg.N_COMPONENTS, random_state=cfg.SEED),
                         RidgeCV(alphas=cfg.ALPHAS, cv=5))


def lgbm():
    return LGBMRegressor(**cfg.LGBM_PARAMS)


def folds(df, scheme):
    """Return a list of (train, test) index pairs.

    scheme = 'random' -> 5 shuffled folds
    scheme = 'nuts2'  -> 5 folds, all points of a NUTS2 region in the same fold
    """
    if scheme == "random":
        cv = KFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
        return list(cv.split(df))
    if scheme == "nuts2":
        cv = GroupKFold(cfg.N_FOLDS)
        return list(cv.split(df, groups=df["NUTS_2"].astype(str)))
    raise ValueError(scheme)


def cross_validate(df, features, target, splits, model=ridge, sigma2=False):
    """Fit one model per fold. Returns out-of-fold predictions and fold R2.

    With sigma2=True it also returns, for every site, the variance of the
    log-scale residuals of the training part of its fold. The residuals come
    from an inner 5-fold cross-validation on the training sites only, so the
    test sites are never used. This variance is needed for the bias correction
    of the back transformation (errors_gkg).
    """
    X = df[features].to_numpy()
    y = df[target].to_numpy()
    pred = np.full(len(df), np.nan)
    s2 = np.full(len(df), np.nan)
    fold_r2 = []
    for train, test in splits:
        m = model().fit(X[train], y[train])
        pred[test] = m.predict(X[test])
        fold_r2.append(r2_score(y[test], pred[test]))
        if sigma2:
            inner = KFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
            res = y[train] - cross_val_predict(model(), X[train], y[train], cv=inner)
            s2[test] = np.var(res)
    if sigma2:
        return pred, np.array(fold_r2), s2
    return pred, np.array(fold_r2)


def errors_gkg(obs_gkg, pred_log, s2=None):
    """RMSE, MAE, median absolute error, mean bias and R2 in g/kg.

    Without s2, predictions are back-transformed with exp(x) - 1, which gives the
    median of the predicted SOC. With s2, the variance of the log-scale residuals,
    they are back-transformed with exp(x + s2/2) - 1, the usual correction for
    log-normal errors, which gives the mean.
    """
    obs = np.asarray(obs_gkg, dtype=float)
    x = np.asarray(pred_log, dtype=float)
    pred = np.expm1(x) if s2 is None else np.exp(x + np.asarray(s2) / 2) - 1
    err = pred - obs
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "medae": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(r2_score(obs, pred)),
    }


def concordance(obs, pred):
    """Lin's concordance correlation coefficient."""
    obs, pred = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    cov = np.mean((obs - obs.mean()) * (pred - pred.mean()))
    return float(2 * cov / (obs.var() + pred.var() + (obs.mean() - pred.mean()) ** 2))


def rpiq(obs, pred):
    """Ratio of performance to interquartile range: IQR of the observations / RMSE."""
    obs, pred = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    q1, q3 = np.percentile(obs, [25, 75])
    return float((q3 - q1) / np.sqrt(np.mean((pred - obs) ** 2)))
