 
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit


class DataHandler:
    """
    A class to handle loading, processing, and preparing datasets for machine learning tasks.
    """

    def __init__(self, filepath):
        """
        Initialises the DataHandler with the file path to the dataset.

        Args:
            filepath (str): The file path to the CSV file containing the dataset.
        """
        self.filepath = filepath
        self.df = None

    def load_data(self):
        """
        Loads the dataset from the specified file path and assigns appropriate column names.
        Additionally, applies min-max scaling to the target column.

        Returns:
            pd.DataFrame: The loaded and processed dataframe.
        """
        # The CSV has a header row (vx, vy, omega, theta, x, y, e_x); replace it
        # with the names used throughout this pipeline.
        self.df = pd.read_csv(self.filepath, header=0)
        self.df.columns = [
            "dv_xpdt",
            "dv_ypdt",
            "domegadt",
            "dthetadt",
            "dx_dt",
            "dy_dt",
            "target",
        ]
        # self.df[['dx_dt', 'dy_dt']] = 0
        # Uncomment the next line to visualise the dataframe in a GUI
        # show(self.df)
        # self.min_max_scale_target()
        return self.df

    def min_max_scale_target(self, target_column="target"):
        """
        Applies min-max scaling to the specified target column within the dataframe.

        Args:
            target_column (str): The name of the column to scale. Defaults to 'target'.

        Returns:
            pd.DataFrame: The dataframe with the scaled target column.

        Raises:
            ValueError: If the target column is not found in the dataframe.
        """
        # if target_column in self.df.columns:
        #     min_val = self.df[target_column].min()
        #     max_val = self.df[target_column].max()
        #     self.df[target_column] = (self.df[target_column] - min_val) / (
        #         max_val - min_val
        #     )
        #     print(
        #         f"Min-max scaling applied to {target_column}: min={min_val}, max={max_val}"
        #     )
        # else:
        #     print(f"Column '{target_column}' not found in the DataFrame.")
        return self.df

    @staticmethod
    def state_groups(states, tol=1e-6):
        """One group id per flight state (same as Lab3/drone_data.py).

        Copies of the same state differ by floating-point noise (up to ~1e-9),
        so exact matching found 39,888 "states" where there are ~3,400, and put
        copies of one state in both train and test. Rounding has the same
        problem at the rounding boundaries, so each column is clustered instead:
        sorted values closer than tol count as equal.
        """
        ids = {}
        for col in states.columns:
            values = states[col].values
            order = np.argsort(values, kind="stable")
            cluster = np.concatenate([[0], np.cumsum(np.diff(values[order]) > tol)])
            ids[col] = np.empty(len(values), dtype=np.int64)
            ids[col][order] = cluster
        return pd.DataFrame(ids).groupby(list(states.columns), sort=False).ngroup().values

    def prepare_datasets(
        self, target_column="target", test_size=0.1, random_state=20, batch_size=32
    ):
        """
        Prepares TensorFlow datasets for training and testing.

        Args:
            target_column (str): The name of the target column. Defaults to 'target'.
            test_size (float): The proportion of the dataset to include in the test split. Defaults to 0.1.
            random_state (int): The seed for random operations to ensure reproducibility. Defaults to 20.
            batch_size (int): The batch size for the TensorFlow datasets. Defaults to 32.

        Returns:
            tuple: A tuple containing:
                - train_dataset (tf.data.Dataset): The training dataset.
                - test_dataset (tf.data.Dataset): The testing dataset.
                - X_test (pd.DataFrame): The feature set for the test dataset.
                - y_test (pd.Series): The target values for the test dataset.
        """
        X = self.df.drop(target_column, axis=1)
        y = self.df[target_column]

        # Group by flight state (the first four columns): the same state appears
        # in several flights launched from different starting positions, so a
        # random row split leaks test states into training.
        state_cols = ["dv_xpdt", "dv_ypdt", "domegadt", "dthetadt"]
        groups = self.state_groups(self.df[state_cols])
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        train_dataset = (
            tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(buffer_size=1024)
            .batch(batch_size)
        )
        test_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(
            batch_size
        )

        return train_dataset, test_dataset, X_test, y_test
