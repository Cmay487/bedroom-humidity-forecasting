import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.base import BaseEstimator, clone # to clone incoming models in our functions
from sklearn.preprocessing import StandardScaler

def train_val_test_split(df:pd.DataFrame) -> dict:
    """
    Split a DataFrame chronologically into training, validation, and test sets.

    The training data is first split from the test data, then the resulting
    training data is split into training and validation subsets. The Humidity
    column is saved as the target, while Humidity, DailyAvgHumidity, and
    DailyAvgTemperature are removed from the feature sets.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset containing the target and feature columns.

    Returns
    -------
    dict
        Dictionary containing x_train, x_val, x_test, y_train, y_val, y_test,
        and train_df. train_df is a copy of the training features before
        the target and excluded columns are removed.
    """
    df_copy = df.copy()

    train_size = 0.8
    test_size = 1 - train_size

    x_train, x_test = train_test_split(
        df_copy,
        test_size=test_size,
        train_size=train_size,
        random_state=42,
        shuffle=False
        )

    x_train, x_val = train_test_split(
        x_train,
        test_size=test_size,
        train_size=train_size,
        random_state=42,
        shuffle=False
        )

    # extract target
    y_train, y_val, y_test = (
        x_train['Humidity'], 
        x_val['Humidity'], 
        x_test['Humidity']
    )

    # drop target
    cols_to_drop = ['Humidity', 'DailyAvgHumidity', 'DailyAvgTemperature']

    # save a df for eda purposes
    train_df = x_train.copy()

    x_train, x_val, x_test = (
        x_train.drop(columns=cols_to_drop),
        x_val.drop(columns=cols_to_drop),
        x_test.drop(columns=cols_to_drop)
        )

    out_dict = {
        "x_train":x_train,
        "x_val":x_val,
        "x_test":x_test,
        "y_train":y_train,
        "y_val":y_val,
        "y_test":y_test,
        "train_df":train_df
    }

    return out_dict



def ts_cross_validation(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    model: BaseEstimator,
    n_splits: int = 5,
    gap:int=0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Expanding-window time series cross-validation.

    Parameters
    ----------
    x_train : pd.DataFrame
        Training feature data.
    y_train : pd.Series
        Target values corresponding to x_train.
    model : BaseEstimator
        Machine-learning model to clone and fit for each fold.
    features : list[str]
        Feature columns used to train the model.
    n_splits : int, default=5
        Number of time-series cross-validation folds.

    Returns
    -------
    time_series_analysis_df : pd.DataFrame
        One row per test observation across all folds, with fold, actual,
        prediction, and residual columns. The original index is retained.
    model_analysis_df : pd.DataFrame
        One row per fold, indexed by fold, with train_r2, test_r2, mse,
        and rmse columns.
    """
    model_analysis = []
    time_series_analysis = []
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)

    for fold, (train_index, test_index) in enumerate(tscv.split(x_train), start=1):
        # time-ordered subsets -> no leakage
        _x_train_ = x_train.iloc[train_index]
        _x_test_ = x_train.iloc[test_index]
        _y_train_ = y_train.iloc[train_index]
        _y_test_ = y_train.iloc[test_index]

        # scale the data
        x_sc = StandardScaler()
        y_sc = StandardScaler()

        scaled_x_train = x_sc.fit_transform(_x_train_)
        scaled_x_test = x_sc.transform(_x_test_)
        scaled_y_train = y_sc.fit_transform(_y_train_)
        scaled_y_test = y_sc.transform(_y_test_)


        # fresh, unfitted copy of the model for every fold
        fold_model = clone(model)
        fold_model.fit(scaled_x_train, scaled_y_train)

        predictions, scores = get_predictions_and_scores(
            fold_model, scaled_x_test, scaled_y_test, y_sc
        )

        model_analysis = create_model_analysis(model_analysis, fold, scores)
        time_series_analysis.append(create_results(fold, _y_test_, predictions))

    time_series_analysis_df = pd.concat(time_series_analysis)
    model_analysis_df = pd.DataFrame(model_analysis).set_index("fold")
    return time_series_analysis_df, model_analysis_df, fold_model


def get_predictions_and_scores(
    model: BaseEstimator,
    _x_test_: pd.DataFrame,
    _y_test_: pd.Series,
    sc:StandardScaler
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Generate predictions and calculate model scores.

    Parameters
    ----------
    model : BaseEstimator
        Fitted machine-learning model.
    _x_test_ : pd.DataFrame
        Test feature data.
    _y_test_ : pd.Series
        Test target values.

    Returns
    -------
    predictions : np.ndarray
        Predicted values for the test feature data.
    scores : dict[str, float]
        Training R-squared, test R-squared, and test mean squared error.
    """
    scaled_predictions = np.asarray(model.predict(_x_test_))
    y_test_unscaled = sc.inverse_transform(pd.DataFrame(_y_test_))

    #turn predictions back to original form
    predictions = sc.inverse_transform(pd.DataFrame(scaled_predictions))

    # save our scores in dict
    scores = {
        "r2": r2_score(y_test_unscaled, predictions),
        "mse": mean_squared_error(y_test_unscaled, predictions),
        "mape":mean_absolute_percentage_error(y_test_unscaled,predictions)
    }
    return predictions, scores

def create_results(
    fold: int, actual_data: pd.Series, prediction: np.ndarray
) -> pd.DataFrame:
    """
    Create a fold-level DataFrame comparing actual and predicted values.

    Parameters
    ----------
    fold : int
        Cross-validation fold number.
    actual_data : pd.Series
        Actual target values for the fold.
    prediction : np.ndarray
        Predicted target values for the fold.

    Returns
    -------
    pd.DataFrame
        DataFrame containing fold, actual, prediction, and residual columns,
        with actual_data's index preserved.
    """
    fold_df = pd.DataFrame(
        {
            "fold": fold,
            "actual": np.asarray(actual_data).ravel(),
            "prediction": np.asarray(prediction).ravel(),
        },
        index=actual_data.index,
    )
    fold_df["residual"] = fold_df["actual"] - fold_df["prediction"]
    return fold_df


def create_model_analysis(
    model_analysis: list[dict], fold: int, scores: dict[str, float]
) -> list[dict]:
    """
    Append one fold's scores to the accumulated model-analysis results.

    Parameters
    ----------
    model_analysis : list[dict]
        Previously collected results for completed folds.
    fold : int
        Cross-validation fold number.
    scores : dict[str, float]
        Fold scores containing train_r2, test_r2, and mse.

    Returns
    -------
    list[dict]
        Updated model-analysis list with rmse added to the fold result.
    """
    model_analysis.append(
        {"fold": fold, **scores, "rmse": np.sqrt(scores["mse"])}
    )
    return model_analysis


def scale_the_data(
        train:pd.DataFrame, 
        val:pd.DataFrame, 
        test:pd.DataFrame,
        transform_x=True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:

    # convert text into int
    if transform_x:
        scaled_train, scaled_val, scaled_test = (
        sensor_status_transformation(train),sensor_status_transformation(val), sensor_status_transformation(test)
        )
        

    # initiate the scaler
    sc = StandardScaler()
    
    # fit and transform train set
    scaled_train = sc.fit_transform(train)
    columns = sc.feature_names_in_

    # apply to val and test
    scaled_val = sc.transform(val)
    scaled_test = sc.transform(test)

    # preserve data
    scaled_train_out = preserve_data_columns(scaled_train,columns,train.index)
    scaled_val_out = preserve_data_columns(scaled_val,columns,val.index)
    scaled_test_out = preserve_data_columns(scaled_test,columns,test.index)
        

    return (
        scaled_train_out, scaled_val_out, scaled_test_out, sc
    )

def preserve_data_columns(data:pd.DataFrame, columns:list[str], index:pd.Series) -> pd.DataFrame:
    scaled_data = pd.DataFrame(
        data,
        columns=columns,
        index=index
    )
    return scaled_data

def sensor_status_transformation(data:pd.DataFrame):
    # change the data type of sensor status into 1 and 0
    data['Sensor_Status'] = data['Sensor_Status'].apply(lambda x: 1 if x=='On' else 0)
    return data


def time_feature(data:pd.DataFrame) -> pd.DataFrame:
    # time features
    data["month_sin"] = np.sin(2 * np.pi * (data.index.month - 1) / 12)
    data["month_cos"] = np.cos(2 * np.pi * (data.index.month- 1) / 12)

    # minute feature
    minute_of_day = data.index.hour * 60 + data.index.minute

    data["mod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    data["mod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    
    return data