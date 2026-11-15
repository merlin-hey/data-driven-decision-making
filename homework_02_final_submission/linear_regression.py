import numpy as np 
from interfaces import LossFunction, LossFunctionClosedFormMixin, LinearRegressionInterface, AbstractOptimizer
from descents import AnalyticSolutionOptimizer
from typing import Dict, Type, Optional, Callable
from abc import abstractmethod, ABC
from scipy.sparse import issparse
from scipy.sparse.linalg import svds



class MSELoss(LossFunction, LossFunctionClosedFormMixin):

    def __init__(self, analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):

        if analytic_solution_func is None:
            self.analytic_solution_func = self._plain_analytic_solution
        else:
            self.analytic_solution_func = analytic_solution_func

        

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета
        w: np.ndarray, вектор весов

        returns: float, значение MSE на данных X,y для весов w
        """
        errors = X @ w - y
        return np.mean(errors ** 2)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета
        w: np.ndarray, вектор весов

        returns: np.ndarray, численный градиент MSE в точке w
        """
        errors = X @ w - y
        return 2 * X.T @ errors / X.shape[0]

    def analytic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Возвращает решение по явной формуле (closed-form solution)

        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, оптимальный по MSE вектор весов, вычисленный при помощи аналитического решения для данных X, y
        """
        # Функция-диспатчер в одну из истинных функций для вычисления решения по явной формуле (closed-form)
        # Необходима в связи c наличием интерфейса analytic_solution у любого лосса; 
        # self-injection даёт возможность выбирать, какое именно closed-form решение использовать
        return self.analytic_solution_func(X, y)
        
    
    @classmethod
    def _plain_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, вектор весов, вычисленный при помощи классического аналитического решения
        """
        return np.linalg.inv(X.T @ X) @ X.T @ y
    
    @classmethod
    def _svd_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, вектор весов, вычисленный при помощи аналитического решения на SVD
        """
        min_dimension = min(X.shape)
        if min_dimension == 1:
            return np.linalg.pinv(X) @ y
        U, singular_values, VT = svds(
            X,
            k=min_dimension - 1,
            which='LM',
            solver='arpack',
            tol=0,
            maxiter=10000,
        )
        order = np.argsort(singular_values)[::-1]
        U = U[:, order]
        singular_values = singular_values[order]
        VT = VT[order]
        return VT.T @ ((U.T @ y) / singular_values)


class L2Regularization(LossFunction):

    def __init__(self, core_loss: LossFunction, mu_rate: float = 1.0,
                 analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):
        self.core_loss = core_loss
        self.mu_rate = mu_rate

        # analytic_solution_func is meant to be passed separately, 
        # as it is not linear to core solution
    

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        return self.core_loss.loss(X, y, w) + self.mu_rate / 2 * np.sum(w ** 2)


    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:

        core_part = self.core_loss.gradient(X, y, w)

        penalty_part = self.mu_rate * w
        return core_part + penalty_part


class LogCoshLoss(LossFunction):
    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        errors = X @ w - y
        return np.mean(np.log(np.cosh(errors)))

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        errors = X @ w - y
        return X.T @ np.tanh(errors) / X.shape[0]


class HuberLoss(LossFunction):
    def __init__(self, delta: float = 1.0):
        self.delta = delta

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        errors = X @ w - y
        absolute_errors = np.abs(errors)
        values = np.where(
            absolute_errors <= self.delta,
            0.5 * errors ** 2,
            self.delta * absolute_errors - 0.5 * self.delta ** 2,
        )
        return np.mean(values)

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        errors = X @ w - y
        clipped_errors = np.clip(errors, -self.delta, self.delta)
        return X.T @ clipped_errors / X.shape[0]



class CustomLinearRegression(LinearRegressionInterface):
    def __init__(
        self,
        optimizer: AbstractOptimizer,
        # l2_coef: float = 0.0,
        loss_function: LossFunction = MSELoss()
    ):
        self.optimizer = optimizer
        self.optimizer.set_model(self)

        # self.l2_coef = l2_coef
        self.loss_function = loss_function
        self.loss_history = []
        self.w = None
        self.X_train = None
        self.y_train = None
        

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        returns: np.ndarray, вектор \hat{y}
        """
        return X @ self.w

    def compute_gradients(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> np.ndarray:
        """
        returns: np.ndarray, градиент функции потерь при текущих весах (self.w)
        Если переданы аргументы, то градиент вычисляется по ним, иначе - по self.X_train и self.y_train
        """
        if X_batch is None:
            X_batch = self.X_train
        if y_batch is None:
            y_batch = self.y_train
        return self.loss_function.gradient(X_batch, y_batch, self.w)


    def compute_sample_gradients(self, X_batch=None, y_batch=None):
        if X_batch is None:
            X_batch = self.X_train
        if y_batch is None:
            y_batch = self.y_train
        errors = X_batch @ self.w - y_batch
        if isinstance(self.loss_function, L2Regularization):
            core_loss = self.loss_function.core_loss
            penalty = self.loss_function.mu_rate * self.w
        else:
            core_loss = self.loss_function
            penalty = 0
        if isinstance(core_loss, MSELoss):
            scale = 2 * errors
        elif isinstance(core_loss, LogCoshLoss):
            scale = np.tanh(errors)
        elif isinstance(core_loss, HuberLoss):
            scale = np.clip(errors, -core_loss.delta, core_loss.delta)
        else:
            raise NotImplementedError('Per-object gradients are not implemented for this loss')
        if issparse(X_batch):
            gradients = X_batch.multiply(scale[:, None]).toarray()
        else:
            gradients = scale[:, None] * X_batch
        return gradients + penalty


    def compute_loss(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> float:
        """
        returns: np.ndarray, значение функции потерь при текущих весах (self.w) по self.X_train, self.y_train
        Если переданы аргументы, то градиент вычисляется по ним, иначе - по self.X_train и self.y_train
        """
        if X_batch is None:
            X_batch = self.X_train
        if y_batch is None:
            y_batch = self.y_train
        return self.loss_function.loss(X_batch, y_batch, self.w)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Инициирует обучение модели заданным функцией потерь и оптимизатором способом.
        
        X: np.ndarray, 
        y: np.ndarray
        """
        self.X_train, self.y_train = X, y
        self.w = np.zeros(X.shape[1])
        self.optimizer.optimize()
