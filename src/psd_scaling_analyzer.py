'''Analyzes the linearity of a PSD model's predictions by scaling initial conditions.'''

"""
Technical approach.

We are given an affine system of ODEs, which we can write as:
    dx/dt = A x + b
where x is the state vector, A is a matrix, and b is a vector. The solution to this system is:
    x(t) = exp(A t) x(0) + f^*(t)
where x(0) is the initial condition and f^*(t) = A^{-1} (exp(A t) - I) b is the particular solution.
We linearize this by constructing 
    z(t) = x(t) - f^*(t) = exp(A t) x(0)
This means that if we scale the initial condition by a factor of k, then the solution scales by the same factor:
    z_k(t) = k exp(A t) x(0))

Code structure.
The PSDSensitivityAnalyzer class is designed to analyze the sensitivity of a PSD model's predictions to
"""

from typing import List, Dict, Union

import collections
import matplotlib.pyplot as plt # type: ignore
import pandas as pd # type: ignore

import src.constants as cn # type: ignore
from src.model import Model # type: ignore
from src.psd_analyzer import PSDAnalyzer # type: ignore
from src.score import Score # type: ignore
from src.timecourse import Timecourse # type: ignore


PredictionResult = collections.namedtuple('PredictionResult',
        ['dataframe', 'auc', 'accuracy'])

class PSDScalingAnalyzer(object):
    '''Analyzes the scaling of initial conditions'''
    def __init__(self, biomodel_id: Union[str, int],
            scaling_percents: List[int] = [0, 5, 20],
            min_accuracy: float = cn.DEF_MIN_ACCURACY,
            accuracy_stat: str = cn.DEF_ACCURACY_STAT,
    )->None:
        """
        Args:
            biomodel_id (Union[str, int]): ID of the biomodel to analyze
            scaling_percents (List[int], optional): list of scaling percentages to analyze.
                Defaults to [0, 5, 20].
            min_accuracy (float): minimum accuracy for selecting the best PSD model.
            accuracy_stat (str): statistic used to aggregate species accuracies
                into a model accuracy.

        The perturbed timecourses are simulated on the same time grid as the
        PSD's training data, which PiecewiseSystemDiscovery.predict requires.
        """
        self._biomodel_num, self._biomodel_name = Model.getModelNumberAndName(biomodel_id)
        self._model = Model.makeBiomodel(self._biomodel_name)
        self.scaling_percents = scaling_percents
        self._psd_analyzer = PSDAnalyzer(biomodel_id, min_accuracy=min_accuracy,
                accuracy_stat=accuracy_stat)
        self._psd = self._psd_analyzer.makeBestPSD()
        # The PSD's predict() requires the test time grid to match its training grid.
        self._num_point = len(self._psd.training_df)
        self._end_time = float(self._psd.training_df.index[-1])
        self._timecourse_dct = self._makeTimecourses()

    def _makeTimecourses(self) -> Dict[int, pd.DataFrame]:
        """Generates timecourse data for each scaling factor.

        The deviation-0 entry reuses the PSD's training dataframe, which is
        exactly the unperturbed timecourse on that grid.

        Returns:
            Dict[int, pd.DataFrame]: dictionary mapping deviations to generated timecourse dataframes
        """
        dct: Dict[int, pd.DataFrame] = {}
        for percent in self.scaling_percents:
            if percent == 0:
                dct[percent] = self._psd.training_df.copy()
            else:
                dct[percent] = Timecourse(self._model, num_point=self._num_point,
                        end_time=self._end_time,
                        perturbation_value_fraction=percent / 100.0).timecourse_df
        return dct

    def predict(self) -> PredictionResult:
        """Predicts the sensitivity of PSD to initial conditions.

        For each deviation, computes the accuracy of the PSD model (fitted on
        the unperturbed timecourse) against the corresponding perturbed
        timecourse. The AUC is a property of the fitted PSD model and is the
        same for all deviations.

        Returns:
            PredictionResult: 
                dataframe: column name 'percent'
                    values are the accuracy of the scaled
        """
        raise NotImplementedError("This method is not yet implemented.")