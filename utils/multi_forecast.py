import pandas as pd
from sklearn.base import BaseEstimator, clone # to clone incoming models in our functions
import seaborn as sns
import matplotlib.pyplot as plt
from utils.ml_pipeline import ts_cross_validation
from utils.config import title_params


class DirectModelFramework:
    """Train and cross-validate a model for multiple resampling intervals.

    The class creates one model for each interval from 1 to ``intervals`` minutes.
    It can either fit each model directly or run time-series cross-validation.
    """

    def __init__(self, model: BaseEstimator, 
                 intervals:int=15, lags=(0, 1, 2, 5, 10, 15), 
                 **kwargs):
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
        self.intervals = range(1, intervals + 1)
        self.lags = lags
        self.window=5

        # extract train and test
        self.x_train = kwargs.get("x_train")
        self.y_train = kwargs.get("y_train")
        
        # add catch when train is not provided 
        if self.x_train is None or self.y_train is None:
          raise ValueError("x_train and y_train must be provided")


        # establish if we are running cv
        self.cv = kwargs.get("cross_validation", False) # true/false
        self.cv_stats = kwargs.get("cv_stats", False) # true/false

        # to save model cv stats
        if self.cv_stats:
             self.stats_dict = dict()

    def make_features(self) -> pd.DataFrame:
        """Each row holds only what is known at that timestamp."""
        # regular 1-minute grid, so 1 row = 1 minute
        y = self.y_train.asfreq("1min").copy()
        features = self.x_train.asfreq("1min").copy()

        for lag in self.lags:
            features[f"humidity_lag_{lag}"] = y.shift(lag)
        
        features["humidity_rolling_mean"] = y.rolling(self.window).mean()
        features["humidity_rolling_max"] = y.rolling(self.window).max()
        features["humidity_rolling_min"] = y.rolling(self.window).min()

        return features.dropna()
    
    def make_target(self, index: pd.Index, interval: int) -> pd.Series:
        """The humidity h minutes after each origin."""

        # shift the time series t + n so that 
        # w(y_t) -> model -> y_hat_t+n | y_t+n
        # Direct method: shift only the target by -n, so row t is paired with y_{t+n}
        y = self.y_train.asfreq("1min").shift(-interval).reindex(index).dropna()
        return y
    
    def cross_validate(self) -> pd.DataFrame:
        features = self.make_features()

        for interval in self.intervals:
            target = self.make_target(features.index, interval)
            x_h = features.loc[target.index]

            time_series_analysis_df, model_analysis_df, fold_model = ts_cross_validation(
                x_train=x_h,y_train=target,model=self.model,n_splits=5,gap=interval
                )

            # save the results
            self.out_dict[f"interval_{interval}"] = {
                "model":fold_model, 
                "time_series_results":time_series_analysis_df,
                "model_results":model_analysis_df,
                "x":x_h,
                "y":target,
                "features":features.columns.to_list()
                }

        # viz the results
        self.show_cv_results()

        # get cv stats for further analysis
        self.get_cv_stats()

        

        return self.out_dict, self.stats_dict
    
    def extract_cv_results_from_dict(self) -> pd.DataFrame:
          """Combine model-analysis results from all intervals into one DataFrame.
          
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
    
    def get_cv_stats(self):
        """Calculate summary statistics for each cross-validation score.

        Returns:
            None. Mean, standard deviation, minimum, and maximum values are
            stored in ``self.stats_dict`` for RMSE, R-squared, and MAPE.
        """
        self.stats_dict = dict()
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

    def show_cv_results(self):
            """
            Plot R-squared, RMSE, and MAPE across cross-validation folds.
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
    
    def adjust_the_plots(self,axes:object):
          """Apply titles, labels, legends, and layout to the CV plots.

          Args:
              axes: Matplotlib axes for the R-squared, RMSE, and MAPE plots.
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
    
    def fit_the_model(self): 
        features = self.make_features()
        
        for interval in self.intervals:
            target = self.make_target(features.index, interval)
            x_h = features.loc[target.index]

            trained_model = clone(self.model)

            # fit the model
            trained_model.fit(x_h,target)

            # save the model to our out_dict
            self.out_dict[f"interval_{interval}"] = {
                 "Model":trained_model,
                 "x" : x_h,
                 "y" : target
            }

        return self.out_dict
              


            
