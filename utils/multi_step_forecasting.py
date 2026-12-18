import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, clone # to clone incoming models in our functions
import seaborn as sns
import matplotlib.pyplot as plt
from utils.ml_pipeline import ts_cross_validation
from utils.config import title_params

class DirModel:
    """Train and cross-validate a model for multiple resampling intervals.

    The class creates one model for each interval from 1 to ``intervals`` minutes.
    It can either fit each model directly or run time-series cross-validation.
    """

    def __init__(self, model: BaseEstimator, intervals:int=15, **kwargs):
        """Initialize the directory model wrapper.

        Args:
            model: Scikit-learn compatible estimator used as the base model.
                It is cloned so the supplied estimator remains unchanged.
            intervals: Number of interval models to create, in minutes. The range
                includes 1 minute through this value.
            **kwargs: Optional keyword arguments:
                x_train: Training features with a datetime index.
                y_train: Training target with a datetime index.
                cross_validation: Whether to run time-series cross-validation.
                cv_stats: Whether to calculate and return summary statistics.

        Raises:
            ValueError: If ``x_train`` or ``y_train`` is not provided.
        """

        # take a copy of our blank model
        self.model = clone(model)
        self.out_dict = dict()
        self.intervals = intervals

        # extract train and test
        self.x_train = kwargs.get("x_train")
        self.y_train = kwargs.get("y_train")


        # establish if we are running cv
        self.cv = kwargs.get("cross_validation", False) # true/false
        self.cv_stats = kwargs.get("cv_stats", False) # true/false

        if self.cv_stats:
             self.stats_dict = dict()

        # add catch when train is not provided 
        if self.x_train is None or self.y_train is None:
          raise ValueError("x_train and y_train must be provided")

    def create_intervals(self):
        """Create and store a model for every configured interval.

        Args:
            None.

        Returns:
            None. Models and results are stored in ``self.out_dict``.
        """

        # train n models on different intervals of the data
        for interval in range(1,self.intervals+1): # 15 mins

            # filter data to interval
            interval_x_train = self.x_train.resample(f"{interval}min").first()
            interval_y_train = self.y_train.resample(f"{interval}min").first()

            # engineer the lagged features
            interval_x_train,interval_y_train = self.feature_engineering(
                 interval_x_train,interval_y_train,interval
                 )

            # store the models
            if self.cv:
                 self.run_cv_and_save(interval_x_train,interval_y_train,interval)
            else:
                 self.train_and_save(interval_x_train,interval_y_train,interval)

        if self.cv:
             self.show_cv_results()   
    def run_cv_and_save(
              self, 
              interval_x_train:pd.DataFrame,
              interval_y_train:pd.Series,
              interval:int 
              ):
          """Run cross-validation for one interval and save its results.

          Args:
              interval_x_train: Resampled training features for this interval.
              interval_y_train: Resampled training target for this interval.
              interval: Interval length, in minutes.

          Returns:
              None. Cross-validation artifacts are stored in ``self.out_dict``.
          """

          # create feature list
          features = interval_x_train.columns.to_list()

          # run cv created earlier!
          results_df, model_analysis_df, model = ts_cross_validation(
               interval_x_train, 
               interval_y_train, 
               self.model
               )

          # save results
          self.out_dict[f"interval_{interval}"] = {
               "DT":model, 
               "time_series_results":results_df,
               "model_results":model_analysis_df,
               "x":interval_x_train,
               "y":interval_y_train,
               "features":features
               } 

    def show_cv_results(self):
          """Plot R-squared, RMSE, and MAPE across cross-validation folds.

          Args:
              None.

          Returns:
              None. Displays a Matplotlib figure and line plots.
          """

          results_df = self.extract_cv_results_from_dict()

          palette = sns.color_palette("muted", 15)

          fig, axes = plt.subplots(
                    nrows=3,
                    ncols=1,
                    figsize=(12, 6),
                    sharex=True,
                    gridspec_kw={'hspace': 0.15}
               )

          # plots
          for idx, i in enumerate(['r2','rmse','mape']):
               sns.lineplot(
                    data=results_df,
                    x='fold',
                    y=i,
                    hue=results_df.index, 
                    palette=palette,
                    marker='o',
                    ax=axes[idx]
               )


          # make final adjustments to plots
          self.adjust_the_plots(axes)


    def extract_cv_results_from_dict(self) -> pd.DataFrame:
          """Combine model-analysis results from all intervals into one DataFrame.

          Args:
              None.

          Returns:
              A DataFrame containing cross-validation fold results for every
              interval. The index identifies each model interval.
          """

          # Combine model results into a single DataFrame
          model_analysis_df = pd.concat(
          {
               name: model['model_results']
               for name, model in self.out_dict.items()
          },
          names=['model', 'fold']
          ).reset_index(level='fold')

          return model_analysis_df

    def adjust_the_plots(self,axes:object):
          """Apply titles, labels, legends, and layout to the CV plots.

          Args:
              axes: Matplotlib axes for the R-squared, RMSE, and MAPE plots.

          Returns:
              None. Updates the supplied axes and current Matplotlib figure.
          """
          
          # set title
          plt.suptitle(
               'Humidity Forecast Results',
               **title_params
               );
          
          axes[0].ticklabel_format(style='plain', axis='y', useOffset=False)
          # adjust the legend to 1 legend and 
          # adjust the y-labels
          for i, ax in enumerate(axes):
               ax.grid(False)
               if i == 0:
                    # set y labels
                    ax.set_ylabel('R2');
                    ax.legend(
                         title='Model',
                         bbox_to_anchor=(1.02, 1),
                         loc='upper left',
                         borderaxespad=0
                    )
               elif ax.get_legend() is not None:
                    y = "RMSE" if i==1 else "MAPE"
                    ax.set_ylabel(y);
                    ax.get_legend().remove()
                    ax.set_xlabel('Fold');

          sns.despine()
          plt.subplots_adjust(right=0.82)
          plt.tight_layout()   
         
    def train_and_save(
              self,
              interval_x_train:pd.DataFrame,
              interval_y_train:pd.Series, 
              interval:int
              ):
            """Fit a fresh model for one interval and save it with its data.

            Args:
                interval_x_train: Resampled training features for this interval.
                interval_y_train: Resampled training target for this interval.
                interval: Interval length, in minutes.

            Returns:
                None. The fitted model and training data are stored in
                ``self.out_dict``.
            """
            
            # Create a fresh model for this interval
            model = clone(self.model)

            # fit the blank model to the data
            model.fit(interval_x_train, interval_y_train)

            features = interval_x_train.columns.to_list()
            # save to dict
            self.out_dict[f'{interval}_interval_model'] = {
                 "model": model,
                 "X": interval_x_train,
                 "y": interval_y_train,
                 "features":features
          }

    def feature_engineering(
              self, 
              interval_x_train:pd.DataFrame, 
              interval_y_train:pd.Series,
              interval:int
              ) -> tuple[pd.DataFrame,pd.Series]:
        """Create lag and rolling humidity features for one interval.

        Args:
            interval_x_train: Resampled feature DataFrame for this interval.
            interval_y_train: Resampled humidity target Series for this interval.
            interval: Interval length, in minutes, used in generated column names.

        Returns:
            A tuple containing the feature DataFrame and target Series with
            incomplete rows removed and indexes kept aligned.
        """

        #create lagged features that are appropriate to intervalled samples
        shift_val = 1
        interval_x_train[f'lagged_{interval}_mins_humidity'] = interval_y_train.shift(shift_val)

        interval_x_train[f'lagged_{interval}_min_rolling_mean'] = (
             interval_y_train
             .shift(shift_val)
             .rolling(5)
             .mean()
        )

        interval_x_train[f'lagged_{interval}_mins_rolling_median'] = (
             interval_y_train
             .shift(shift_val)
             .rolling(5)
             .median()
        )

        interval_x_train[f'lagged_{interval}_mins_rolling_min'] = (
             interval_y_train
             .shift(shift_val)
             .rolling(5)
             .min()
        )

        interval_x_train[f'lagged_{interval}_mins_rolling_max'] = (
             interval_y_train
             .shift(shift_val)
             .rolling(5)
             .max()
        )
        # I have a lot of data so dropping a small section will likely pose little probblems!
        # Remove rows with incomplete features, keeping X and y aligned
        valid_idx = interval_x_train.dropna().index.intersection(
               interval_y_train.dropna().index
          )

        return (
             interval_x_train.loc[valid_idx].copy(), interval_y_train.loc[valid_idx].copy()
        )
    
    def get_cv_stats(self):
        """Calculate summary statistics for each cross-validation score.

        Args:
            None.

        Returns:
            None. Mean, standard deviation, minimum, and maximum values are
            stored in ``self.stats_dict`` for RMSE, R-squared, and MAPE.
        """

        results_df = self.extract_cv_results_from_dict()
        # print the stats of the fold
        for score in ['rmse', 'r2','mape']:
            stats_results = (
                results_df
                .groupby(results_df.index)[score]
                .agg(['mean', 'std', 'min', 'max'])
            )
            # label the type of score
            stats_results['score'] = score

            # store in dict
            self.stats_dict[score] = stats_results
           
    def create_multi_step_forecast(self) -> dict:
         """Create all interval models and optionally return CV statistics.

         Args:
             None.

         Returns:
             When CV statistics are requested, a tuple is returned containing
             ``(out_dict, stats_dict)``. Otherwise, only ``out_dict`` is returned.
             ``out_dict`` contains the fitted models or cross-validation results
             for each interval.
         """

         # run the interval training for multi-step forecasting
         self.create_intervals()
          
         # show results
         print("Models created:", len(self.out_dict))
         if self.cv_stats:
              # calculate the fold stats
              self.get_cv_stats()

              # return 2 outputs
              return self.out_dict, self.stats_dict
         else:
            # just return the dict
            return self.out_dict
    