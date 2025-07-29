from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd

class SmaCross(Strategy):
    """Simple Moving Average Crossover Strategy"""
    n1 = 10
    n2 = 20

    def init(self):
        close = self.data.Close
        self.sma1 = self.I(SMA, close, self.n1)
        self.sma2 = self.I(SMA, close, self.n2)

    def next(self):
        if crossover(self.sma1, self.sma2):
            self.buy()
        elif crossover(self.sma2, self.sma1):
            self.sell()
    
    @classmethod
    def get_optimization_params(cls):
        """Return optimization parameters for this strategy."""
        return {
            'n1': range(5, 30, 5),
            'n2': range(20, 80, 5),
            'maximize': 'Equity Final [$]',
            'constraint': lambda param: param.n1 < param.n2
        }

def SMA(array, n):
    """Simple Moving Average"""
    return pd.Series(array).rolling(n).mean() 