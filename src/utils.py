import numpy as np
import pandas as pd

def classification_report_dict(y_true, y_pred, y_proba=None):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    out = {}
    out['accuracy'] = accuracy_score(y_true, y_pred)
    out['precision'] = precision_score(y_true, y_pred)
    out['recall'] = recall_score(y_true, y_pred)
    out['f1'] = f1_score(y_true, y_pred)
    if y_proba is not None:
        try:
            out['roc_auc'] = roc_auc_score(y_true, y_proba)
        except:
            out['roc_auc'] = None
    else:
        out['roc_auc'] = None
    return out