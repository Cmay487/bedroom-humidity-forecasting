# trend analysis kenall tau
from scipy import stats

# mankendall test
import pymannkendall as mk

# Stationarity tests
from statsmodels.tsa.stattools import adfuller, kpss

# data analysis
import pandas as pd



class TimeSeriesTests:
    def __init__(self, df:pd.DataFrame,alpha:float=0.05):
        self.df = df
        self.alpha=alpha
    def adf_test(self):
        print("Results of Dickey-Fuller Test:\n")

        # local var for results
        dftest = adfuller(self.df, autolag="AIC", result_object=True)

        self.result = pd.Series(
            [dftest.statistic, dftest.pvalue, dftest.lags, int(dftest.nobs)],
            index=[
                "Test Statistic",
                "p-value",
                "#Lags Used",
                "Number of Observations Used",
            ],
        )
        for key, value in dftest.critical_values.items():
            self.result[f"Critical Value ({key})"] = value

        # print results
        print(self.result)
    def kpss_test(self):

        print("Results of KPSS Test:\n")

        kpsstest = kpss(self.df, regression="c", nlags="auto", result_object=True)
        self.result = pd.Series(
            [kpsstest.statistic, kpsstest.pvalue, kpsstest.lags], 
            index=[
                "Test Statistic", 
                "p-value", 
                "Lags Used"
                ]
        )

        for key, value in kpsstest.critical_values.items():
            self.result[f"Critical Value ({key})"] = value

        print(self.result)
    def kt_test(self):

        print("Results of Kendall-Tau Test:\n")
        # split into time series and y
        x = self.df.index
        y = self.df['Humidity']

        # run test
        ktRes = stats.kendalltau(x,y)

        # save to df
        self.result = pd.Series(
            [ktRes.statistic,ktRes.pvalue],
            index=[
                'Correlation',
                'pvalue'
            ]
        )

        print(self.result)
    def pymankendall_test(self):

        print("Results of Mann-Kendall Test:\n")
        pmRes = mk.original_test(self.df,self.alpha)

        # return results
        self.result = pd.Series(
            [pmRes.trend,pmRes.h,pmRes.slope,pmRes.intercept],
            index=[
                'trend',
                'h',
                'slope',
                'intercept'
            ]
        )

        print(self.result)

        






