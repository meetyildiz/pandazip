import numpy as np
import pandas as pd
import gc
from joblib import Parallel, delayed


class Pandazip:
    """
    Class that gets a Pandas DataFrame and compresses its data to smallest
    feasible datatype per column.
    """

    def __init__(self, pandas_category=True, pandas_int=False, parallel=True, verbose=True):
        self.pandas_category = pandas_category
        self.pandas_int = pandas_int
        self.parallel = parallel
        self.verbose = verbose
        if self.verbose:
            print("Pandazip started")

    def fit_transform(self, data):

        self.compress_lookup  = {'pint': ["Int64"],
                                'int': [np.int8, np.int16, np.int32, np.int64],
                                'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
                                'float': [np.float16, np.float32, np.float64, ]}

        start_size = round(data.memory_usage(deep=False).sum(), 2)
        print("Input size :{}".format(start_size))

        print("Transforming available columns to numeric data type.")
        for col in data.columns:
            if self.verbose:
                print(col)
            dtype = data[col].dtype
            if self._is_temporal(dtype) or self._is_category_candidate(dtype):
                continue
            data[col] = pd.to_numeric(data[col], errors='coerce')


        if self.parallel:
            print("Parallel calculation...")
            data = Parallel(n_jobs=-1)(delayed(self._reduce)
                                                    (data[c]) for c in
                                                    data.columns)
            data = pd.concat(data, axis=1)
        else:
            print("Serial calculation...")
            for col in data.columns:
                if self.verbose:
                    print(col)
                data[col] = self._reduce(data[col])
        
        gc.collect()
        self.dtypes = data.dtypes

        final_size = round(data.memory_usage(deep=False).sum(), 2)
        print("Output size: {}".format(final_size))
        print("Compression rate: {}".format(round((start_size / final_size)*100, 2)))
        return data


    def transform(self, data):
        for col, tp in self.dtypes.items():
            if col not in data.columns:
                continue

            if self._is_temporal(tp):
                data[col] = data[col].astype(tp)
                continue

            # Category columns are not numeric; cast them directly. Values
            # unseen during fitting become NaN. Mask those entries before
            # casting: pandas 4 will reject the implicit coercion of
            # out-of-category values that astype() only warns about today
            # (Pandas4Warning on pandas 3).
            if isinstance(tp, pd.CategoricalDtype):
                s = data[col]
                data[col] = s.where(s.isin(tp.categories)).astype(tp)
                continue

            s = pd.to_numeric(data[col], errors='coerce')

            if pd.api.types.is_extension_array_dtype(tp):
                # Nullable extension types (e.g. Int64) can hold NaNs directly.
                data[col] = s.astype(tp)
            elif np.issubdtype(tp, np.integer) and s.isna().any():
                # Use nullable integer types when the target is a numpy int and NaNs appear.
                data[col] = s.astype('Int64')
            else:
                data[col] = s.astype(tp)
        return data



    @staticmethod
    def _is_temporal(dtype):
        return (pd.api.types.is_datetime64_any_dtype(dtype)
                or pd.api.types.is_timedelta64_dtype(dtype))

    def _is_category_candidate(self, dtype):
        """Return True for dtypes that should be left as categories."""
        if isinstance(dtype, pd.CategoricalDtype):
            return True
        return self.pandas_category and pd.api.types.is_string_dtype(dtype)

    @staticmethod
    def _is_whole_number(s):
        """Return True when all non-null values are whole numbers in int64 range."""
        values = s.dropna()
        if values.empty:
            return True
        int_info = np.iinfo(np.int64)
        return bool(
            (values % 1 == 0).all()
            and values.between(int_info.min, int_info.max).all()
        )

    def _reduce(self, s):
        # Numeric coercion would turn NaT into an ordinary integer.
        if self._is_temporal(s.dtype):
            return s

        # Check if it's already category or string that should be one BEFORE calling to_numeric
        if self._is_category_candidate(s.dtype):
            return s.astype('category')

        s = pd.to_numeric(s, errors='coerce')
        coltype = s.dtype

        if np.issubdtype(coltype, np.integer):
            conv_key = 'int' if s.min() < 0 else 'uint'

        elif np.issubdtype(coltype, np.floating):
            if self.pandas_int and self._is_whole_number(s):
                return s.astype('Int64')
            conv_key = 'float'


        else:
            if self._is_category_candidate(coltype):
                return s.astype('category')

            return s

        # find right candidate
        for cand, cand_info in self._type_candidates(conv_key):
            if s.max() <= cand_info.max and s.min() >= cand_info.min:
                return s.astype(cand)

        return s.astype(cand)

    def _type_candidates(self, k):
        for c in self.compress_lookup[k]:
            i = np.iinfo(c) if 'int' in k else np.finfo(c)
            yield c, i
