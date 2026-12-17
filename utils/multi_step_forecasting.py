import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, clone # to clone incoming models in our functions


class DirModel:
    def __init__(self, model: BaseEstimator, **kwargs):

        # take a copy of our blank model
        self.model = clone(model)
        self.models = dict()

        # extract train and test
        self.x_train = kwargs.get("x_train")
        self.y_train = kwargs.get("y_train")


    def create_intervals(self):
        # train n models on different intervals of the data
        for interval in range(1,16): # 15 mins

            # filter data to interval
            interval_x_train = self.x_train.resample(f"{interval}min").first()
            interval_y_train = self.y_train.resample(f"{interval}min").first()

            # engineer the lagged features
            interval_x_train = self.feature_engineering(interval_x_train,interval_y_train,interval)

            # store the models
            self.train_and_save(interval_x_train,interval_y_train,interval)

            # show results
            print("Models created:", len(self.models))
                
    def train_and_save(
              self,
              interval_x_train:pd.DataFrame,
              interval_y_train:pd.Series, 
              interval:int
              ):
            
            # Create a fresh model for this interval
            model = clone(self.model)
            # fit the blank model to the data
            model.fit(interval_x_train, interval_y_train)

            # save to dict
            self.models[f'{interval}_interval_model'] = model
            

    def feature_engineering(
              self, 
              interval_x_train:pd.DataFrame, 
              interval_y_train:pd.Series,
              interval:int
              ):

        #create lagged features that are appropriate to intervalled samples
        interval_x_train[f'lagged_{interval}_min_humidity'] = interval_y_train.shift(interval).bfill()

        interval_x_train[f'lagged_{interval}_min_humidity_mean'] = (
             interval_y_train
             .shift(interval)
             .rolling(5)
             .mean()
             .bfill()
        )

        interval_x_train[f'lagged_{interval}_min_rolling_median'] = (
             interval_y_train
             .shift(interval)
             .rolling(5)
             .median()
             .bfill()
        )

        interval_x_train[f'lagged_{interval}_min_rolling_min'] = (
             interval_y_train
             .shift(interval)
             .rolling(5)
             .min()
             .bfill()
        )

        interval_x_train[f'lagged_{interval}_min_rolling_max'] = (
             interval_y_train
             .shift(interval)
             .rolling(5)
             .max()
             .bfill()
        )

        return interval_x_train

    def create_multi_step_forecast(self) -> dict:
         self.create_intervals()
         print(self.models.items())
         return self.models

         



