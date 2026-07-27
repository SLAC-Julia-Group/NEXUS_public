"""Shared downstream-task registry for the scan scripts.

Maps a task slug -> {model_type: config_template_path}. Both lr_scan and
fraction_scan select their config templates from here, so a new downstream task
only needs a single entry below — no scan-script edits.
"""

DEFAULT_TASK = "sm_mc"

TASK_CONFIGS = {
    "sm_mc": {
        "fx": "configs/downstream/sm_mc_classification/downstream_classification_fx.yaml",
        "ft": "configs/downstream/sm_mc_classification/downstream_classification_ft.yaml",
        "fs": "configs/downstream/sm_mc_classification/downstream_classification_fs.yaml",
        "it": "configs/downstream/sm_mc_classification/downstream_classification_it.yaml",
    },
    "exotic_mc": {
        "fx": "configs/downstream/exotic_mc_classification/downstream_classification_fx.yaml",
        "ft": "configs/downstream/exotic_mc_classification/downstream_classification_ft.yaml",
        "fs": "configs/downstream/exotic_mc_classification/downstream_classification_fs.yaml",
        "it": "configs/downstream/exotic_mc_classification/downstream_classification_it.yaml",
    },
    "gw": {
        "fx": "GW_challenge/configs/classification/downstream_classification_fx.yaml",
        "ft": "GW_challenge/configs/classification/downstream_classification_ft.yaml",
        "fs": "GW_challenge/configs/classification/downstream_classification_fs.yaml",
        "it": "GW_challenge/configs/classification/downstream_classification_it.yaml",
    },
    "jet_multitask": {
        "fx": "configs/downstream/jet_multitask/downstream_multitask_fx.yaml",
        "ft": "configs/downstream/jet_multitask/downstream_multitask_ft.yaml",
        "fs": "configs/downstream/jet_multitask/downstream_multitask_fs.yaml",
        "it": "configs/downstream/jet_multitask/downstream_multitask_it.yaml",
    },
    "jet_btag": {
        "fx": "configs/downstream/jet_btag/downstream_classification_fx.yaml",
        "ft": "configs/downstream/jet_btag/downstream_classification_ft.yaml",
        "fs": "configs/downstream/jet_btag/downstream_classification_fs.yaml",
        "it": "configs/downstream/jet_btag/downstream_classification_it.yaml",
    },
    "jet_pt_regression": {
        "fx": "configs/downstream/regression/jet_pt_regression/downstream_regression_fx.yaml",
        "ft": "configs/downstream/regression/jet_pt_regression/downstream_regression_ft.yaml",
        "fs": "configs/downstream/regression/jet_pt_regression/downstream_regression_fs.yaml",
        "it": "configs/downstream/regression/jet_pt_regression/downstream_regression_it.yaml",
    },
    "met_regression": {
        "fx": "configs/downstream/regression/metregression/downstream_regression_fx.yaml",
        "ft": "configs/downstream/regression/metregression/downstream_regression_ft.yaml",
        "fs": "configs/downstream/regression/metregression/downstream_regression_fs.yaml",
        "it": "configs/downstream/regression/metregression/downstream_regression_it.yaml",
    },
    "flooding_reg": {
        "fx": "flooding_challenge/configs/regression/downstream_regression_fx.yaml",
        "ft": "flooding_challenge/configs/regression/downstream_regression_ft.yaml",
        "fs": "flooding_challenge/configs/regression/downstream_regression_fs.yaml",
        "it": "flooding_challenge/configs/regression/downstream_regression_it.yaml",
    },
}
