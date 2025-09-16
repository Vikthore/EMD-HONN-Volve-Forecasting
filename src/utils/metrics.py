import numpy as np

def wmape(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    num = np.sum(np.abs(y - yhat))
    den = np.sum(np.abs(y)) + 1e-8
    return (num / den) * 100.0

def mape_bounded(y, yhat, eps=200.0):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = np.maximum(eps, np.abs(y))
    return np.mean(np.abs((y - yhat) / denom)) * 100.0


def mae(y, yhat): 
    return float(np.mean(np.abs(yhat - y)))

def rmse(y, yhat): 
    return float(np.sqrt(np.mean((yhat - y)**2)))

def mape(y, yhat, eps=1e-9):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = np.clip(np.abs(y), eps, None)
    return float(100.0 * np.mean(np.abs(yhat - y) / denom))

def smape(y, yhat, eps=1e-9):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = np.clip(np.abs(y) + np.abs(yhat), eps, None)
    return float(100.0 * np.mean(2.0 * np.abs(yhat - y) / denom))

def coverage(y, lo, hi):
    y = np.asarray(y); lo = np.asarray(lo); hi = np.asarray(hi)
    inside = (y >= lo) & (y <= hi)
    return float(np.mean(inside))
