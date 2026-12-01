# cython: infer_types=True
# cython: language_level=3
# cython: cdivision=True
# cython: wraparound=False
# cython: boundscheck=False
# cython: nonecheck=False
"""
Fast search for the split of a joint probability tree that most reduces the impurity of
its targets: the variance of numeric targets and the Gini impurity of symbolic ones.

Ported from ``jpt.learning.impurity`` of pyjpt 1.3.4, keeping only what
:class:`krrood.probabilistic_models.learning.structure.jpt.jpt.JointProbabilityTree`
uses.
"""

import numpy as np
cimport numpy as np
from libc.math cimport isinf, isnan, log

# %% types and constants

ctypedef double DTYPE_t
ctypedef np.int64_t SIZE_t

cdef DTYPE_t nan = np.nan
cdef DTYPE_t ninf = -np.inf


# %% sorting
# Introsort taken from scikit-learn (BSD-3-Clause),
# https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/tree/_splitter.pyx


cdef inline void sort(DTYPE_t* Xf, SIZE_t* samples, SIZE_t n) noexcept nogil:
    """
    Sort the ``n`` values at ``Xf`` and the sample indices at ``samples`` alike, by the
    values.
    """
    if n == 0:
        return
    cdef int maxd = 2 * <int>(log(n) / log(2.0))
    introsort(Xf, samples, n, maxd)


cdef inline void swap(DTYPE_t* Xf, SIZE_t* samples, SIZE_t i, SIZE_t j) noexcept nogil:
    Xf[i], Xf[j] = Xf[j], Xf[i]
    samples[i], samples[j] = samples[j], samples[i]


cdef inline DTYPE_t median3(DTYPE_t* Xf, SIZE_t n) noexcept nogil:
    """
    Median of three pivot selection, after Bentley and McIlroy (1993).
    """
    cdef DTYPE_t a = Xf[0], b = Xf[n / 2], c = Xf[n - 1]
    if a < b:
        if b < c:
            return b
        elif a < c:
            return c
        else:
            return a
    elif b < c:
        if a < c:
            return a
        else:
            return c
    else:
        return b


cdef inline void introsort(DTYPE_t* Xf, SIZE_t *samples, SIZE_t n, int maxd) noexcept nogil:
    """
    Introsort with median of three pivot selection and three way partition, robust to
    repeated values.
    """
    cdef DTYPE_t pivot
    cdef SIZE_t i, l, r

    while n > 1:
        if maxd <= 0:
            heapsort(Xf, samples, n)
            return
        maxd -= 1

        pivot = median3(Xf, n)

        i = l = 0
        r = n
        while i < r:
            if Xf[i] < pivot:
                swap(Xf, samples, i, l)
                i += 1
                l += 1
            elif Xf[i] > pivot:
                r -= 1
                swap(Xf, samples, i, r)
            else:
                i += 1

        introsort(Xf, samples, l, maxd)
        Xf += r
        samples += r
        n -= r


cdef inline void sift_down(DTYPE_t* Xf, SIZE_t* samples, SIZE_t start, SIZE_t end) noexcept nogil:
    """
    Restore heap order in ``Xf[start:end]`` by moving the maximum to ``start``.
    """
    cdef SIZE_t child, maxind, root

    root = start
    while True:
        child = root * 2 + 1
        maxind = root
        if child < end and Xf[maxind] < Xf[child]:
            maxind = child
        if child + 1 < end and Xf[maxind] < Xf[child + 1]:
            maxind = child + 1

        if maxind == root:
            break
        swap(Xf, samples, root, maxind)
        root = maxind


cdef inline void heapsort(DTYPE_t* Xf, SIZE_t* samples, SIZE_t n) noexcept nogil:
    cdef SIZE_t start, end

    start = (n - 2) / 2
    end = n
    while True:
        sift_down(Xf, samples, start, end)
        if start == 0:
            break
        start -= 1

    end = n - 1
    while end > 0:
        swap(Xf, samples, 0, end)
        sift_down(Xf, samples, 0, end)
        end = end - 1


# %% statistics of a split


cdef inline DTYPE_t compute_gini_improvement(
    DTYPE_t g_p,
    DTYPE_t g_l,
    DTYPE_t g_r,
    SIZE_t n_l,
    SIZE_t n_r,
) noexcept nogil:
    """
    The Gini reduction of one target in [0, 1], relative to the parent's raw
    ``ΣP² − 1``, which must not be zero.
    """
    cdef DTYPE_t w_l = <DTYPE_t> n_l / <DTYPE_t> (n_l + n_r)
    cdef DTYPE_t w_r = 1.0 - w_l
    return (g_p - w_l * g_l - w_r * g_r) / g_p


cdef inline void sum_at(
    DTYPE_t[:, ::1] M,
    SIZE_t[::1] rows,
    SIZE_t[::1] cols,
    DTYPE_t[::1] result
) noexcept nogil:
    """
    Write the sum of each of ``cols`` over ``rows`` of ``M`` into ``result``.
    """
    result[...] = 0
    cdef SIZE_t i, j
    for j in range(cols.shape[0]):
        for i in range(rows.shape[0]):
            result[j] += M[rows[i], cols[j]]


cdef inline void sq_sum_at(
    DTYPE_t[:, ::1] M,
    SIZE_t[::1] rows,
    SIZE_t[::1] cols,
    DTYPE_t[::1] result
) noexcept nogil:
    """
    Write the sum of squares of each of ``cols`` over ``rows`` of ``M`` into ``result``.
    """
    result[...] = 0
    cdef SIZE_t i, j
    cdef DTYPE_t v
    for j in range(cols.shape[0]):
        for i in range(rows.shape[0]):
            v = M[rows[i], cols[j]]
            result[j] += v * v


cdef inline void variances(
    DTYPE_t[::1] sq_sums,
    DTYPE_t[::1] sums,
    SIZE_t n_samples,
    DTYPE_t[::1] result
) noexcept nogil:
    """
    Write the biased variances from the sums and square sums into ``result``.

    The biased variance coincides with the mean squared error, the actual optimization
    target, as in scikit-learn's ``_criterion.pyx``. Fewer than two samples have
    variance zero.
    """
    if n_samples <= 1:
        result[:] = 0
        return

    result[:] = sq_sums
    cdef SIZE_t i
    for i in range(sums.shape[0]):
        result[i] -= sums[i] * sums[i] / <DTYPE_t> n_samples
        result[i] /= <DTYPE_t> n_samples


cdef inline void bincount(DTYPE_t[:, ::1] data,
                          SIZE_t[::1] rows,
                          SIZE_t[::1] cols,
                          SIZE_t[:, ::1] result) noexcept nogil:
    """
    Write the histogram of ``cols`` over ``rows`` of ``data`` into ``result``, indexed
    by value, then by column.
    """
    result[...] = 0
    cdef SIZE_t i, j
    for i in range(rows.shape[0]):
        for j in range(cols.shape[0]):
            result[<SIZE_t> data[rows[i], cols[j]], j] += 1


# %% impurity


cdef class Impurity:
    """
    The search for the split of a range of samples that most reduces the impurity of the
    targets.

    Left and right of a split refer to the samples below and above it in the order of
    the variable split on. An index of ``-1`` marks one that is not set.
    """

    # the preprocessed data, one row per sample
    cdef DTYPE_t [:, ::1] data

    # the indices of the samples, sorted range by range as the tree is induced, and a buffer of them
    cdef readonly SIZE_t [::1] indices, index_buffer

    # the values of the variable currently split on
    cdef readonly DTYPE_t[::1] feat

    # the range of self.indices currently evaluated
    cdef SIZE_t start, end

    # the columns of the numeric, symbolic and all targets
    cdef SIZE_t[::1] numeric_vars, symbolic_vars, all_vars

    # the columns of the numeric and symbolic features
    cdef SIZE_t[::1] numeric_features, symbolic_features

    # the least number of samples on each side of a split
    cdef public DTYPE_t min_samples_leaf

    # the size of the domain of each symbolic target
    cdef SIZE_t[::1] symbols

    cdef SIZE_t n_num_vars, n_sym_vars, max_sym_domain, n_vars, n_num_vars_total, n_sym_vars_total, n_vars_total

    # histograms of the symbolic targets, indexed by value, then by target
    cdef SIZE_t[:, ::1] symbols_left, symbols_total

    cdef DTYPE_t[::1] gini_impurities

    # whether each symbolic target scores one minus its Gini reduction
    cdef SIZE_t[::1] invert_impurity

    # sums and square sums of the numeric targets, over all samples and left of the split
    cdef DTYPE_t[::1] variances_total, sums_left, sq_sums_left, sums_total, sq_sums_total

    # the variance of each numeric target below which no split is needed; 0 for none
    cdef DTYPE_t[::1] max_variances

    # the least improvement of each feature, numeric features first, then symbolic ones
    cdef DTYPE_t[::1] min_improvements

    # the columns of all features, numeric ones first
    cdef SIZE_t[::1] features

    cdef SIZE_t n_features

    # the position of the best split within the evaluated range
    cdef readonly SIZE_t best_split_pos

    # the column of the variable of the best split
    cdef readonly SIZE_t best_var

    cdef readonly DTYPE_t max_impurity_improvement

    # for each feature column, the indices into the numeric and symbolic targets it depends on, ended by -1
    cdef readonly SIZE_t[:, ::1] numeric_dependency_matrix
    cdef readonly SIZE_t[:, ::1] symbolic_dependency_matrix

    def __init__(
        self,
        *,
        minimum_samples_per_leaf,
        numeric_targets,
        symbolic_targets,
        inverted_symbolic_targets,
        symbolic_variable_count,
        numeric_variable_count,
        numeric_features,
        symbolic_features,
        symbolic_domain_sizes,
        maximum_variances,
        minimum_impurity_improvements,
        dependencies,
    ):
        """
        :param minimum_samples_per_leaf: The least number of samples on each side of a split.
        :param numeric_targets: The columns of the numeric targets.
        :param symbolic_targets: The columns of the symbolic targets.
        :param inverted_symbolic_targets: Per symbolic target, whether it scores one minus its Gini reduction.
        :param symbolic_variable_count: The number of symbolic variables.
        :param numeric_variable_count: The number of numeric variables.
        :param numeric_features: The columns of the numeric features.
        :param symbolic_features: The columns of the symbolic features.
        :param symbolic_domain_sizes: The size of the domain of each symbolic target.
        :param maximum_variances: Per numeric target, the variance below which no split is needed, or 0.
        :param minimum_impurity_improvements: The least improvement of each feature, numeric ones first.
        :param dependencies: The target columns each feature column depends on.
        """
        self.min_samples_leaf = minimum_samples_per_leaf
        self.data = self.feat = self.index_buffer = self.indices = None
        self.start = self.end = -1
        self.best_var = -1
        self.best_split_pos = -1
        self.max_impurity_improvement = 0

        self.numeric_vars = numeric_targets
        self.symbolic_vars = symbolic_targets
        self.invert_impurity = inverted_symbolic_targets
        self.n_sym_vars = len(self.symbolic_vars)
        self.n_num_vars = len(self.numeric_vars)
        self.n_sym_vars_total = symbolic_variable_count
        self.n_num_vars_total = numeric_variable_count
        self.all_vars = np.concatenate((self.numeric_vars, self.symbolic_vars))
        self.n_vars = self.all_vars.shape[0]
        self.n_vars_total = self.n_sym_vars_total + self.n_num_vars_total

        self.numeric_features = numeric_features
        self.symbolic_features = symbolic_features
        self.features = np.concatenate((self.numeric_features, self.symbolic_features))
        self.n_features = self.features.shape[0]

        if self.n_sym_vars:
            self.symbols = symbolic_domain_sizes
            self.max_sym_domain = max(self.symbols)
            histogram_shape = (self.max_sym_domain, self.n_sym_vars)
            self.symbols_total = np.ndarray(shape=histogram_shape, dtype=np.int64)
            self.symbols_left = np.ndarray(shape=histogram_shape, dtype=np.int64)
            self.gini_impurities = np.ndarray(shape=self.n_sym_vars, dtype=np.float64)

        if self.n_num_vars:
            self.sums_total = np.ndarray(self.n_num_vars, dtype=np.float64)
            self.sq_sums_total = np.ndarray(self.n_num_vars, dtype=np.float64)
            self.variances_total = np.ndarray(self.n_num_vars, dtype=np.float64)
            self.max_variances = maximum_variances
            self.sums_left = np.ndarray(self.n_num_vars, dtype=np.float64)
            self.sq_sums_left = np.ndarray(self.n_num_vars, dtype=np.float64)

        self.min_improvements = minimum_impurity_improvements

        cdef SIZE_t idx_var
        cdef SIZE_t[::1] indices
        cdef SIZE_t n = self.n_vars_total
        cdef SIZE_t t = self.n_vars
        self.numeric_dependency_matrix = np.full((n, t), -1, dtype=np.int64)
        self.symbolic_dependency_matrix = self.numeric_dependency_matrix.copy()

        # a feature that is also a target does not score the reduction of its own impurity
        for idx_var in self.features:
            indices = np.array([
                i_num for i_num, i_var in enumerate(self.numeric_vars)
                if i_var in dependencies[idx_var] and i_var != idx_var
            ], dtype=np.int64)
            if indices.shape[0]:
                self.numeric_dependency_matrix[idx_var, :indices.shape[0]] = indices

            indices = np.array([
                i_sym for i_sym, i_var in enumerate(self.symbolic_vars)
                if i_var in dependencies[idx_var] and i_var != idx_var
            ], dtype=np.int64)
            if indices.shape[0]:
                self.symbolic_dependency_matrix[idx_var, :indices.shape[0]] = indices

    cdef inline int check_max_variances(self, DTYPE_t[::1] variances) noexcept nogil:
        """
        :return: Whether a numeric target still needs a split: one of its variances
            exceeds its maximum, or no target has a maximum at all.
        """
        cdef SIZE_t i
        cdef int any_limit = 0
        for i in range(self.n_num_vars):
            if self.max_variances[i] > 0:
                any_limit = 1
                if variances[i] > self.max_variances[i]:
                    return True
        if not any_limit:
            return True
        return False

    cpdef void setup(Impurity self, DTYPE_t[:, ::1] data, SIZE_t[::1] indices):
        """
        Set the preprocessed data and the indices of its samples, which
        :meth:`compute_best_split` sorts range by range.
        """
        self.data = data
        self.feat = np.ndarray(shape=data.shape[0], dtype=np.float64)
        self.indices = indices
        self.index_buffer = np.ndarray(shape=indices.shape[0], dtype=np.int64)

    cdef inline SIZE_t has_numeric_vars(Impurity self, SIZE_t except_var=-1) noexcept nogil:
        """
        :return: The number of numeric targets, without ``except_var`` if it is one.
        """
        cdef SIZE_t offset = 0
        cdef SIZE_t i
        if except_var >= 0:
            for i in range(self.n_num_vars):
                if self.numeric_vars[i] == except_var:
                    offset = 1
                    break
        return self.n_num_vars - offset

    cdef inline SIZE_t has_symbolic_vars(Impurity self) noexcept nogil:
        return self.n_sym_vars

    cdef inline void gini_impurity(Impurity self,
                                   SIZE_t[:, ::1] counts,
                                   SIZE_t n_samples,
                                   DTYPE_t[::1] result) noexcept nogil:
        """
        Write the raw ``ΣP(c)² − 1`` of each symbolic target into ``result``.

        It is zero for a pure partition, a target with a single value domain and an empty
        partition, and negative otherwise. Slots of targets whose counts were not updated
        hold meaningless values.
        """
        cdef SIZE_t i, j, n_local
        cdef DTYPE_t sum_sq
        result[...] = 0
        for i in range(self.n_sym_vars):
            if self.symbols[i] == 1:
                continue

            n_local = 0
            sum_sq = 0
            for j in range(self.symbols[i]):
                if counts[j, i] > 0:
                    n_local += 1
                sum_sq += <DTYPE_t> counts[j, i] * counts[j, i]

            if n_local <= 1 or n_samples <= 0:
                result[i] = 0
            else:
                result[i] = sum_sq / <DTYPE_t> (n_samples * n_samples) - 1.0

    cdef inline SIZE_t col_is_constant(Impurity self, SIZE_t start, SIZE_t end, SIZE_t col) noexcept nogil:
        """
        :return: 1 if column ``col`` holds one value in the rows ``start`` to ``end`` of
            :attr:`indices`, -1 if it holds an infinite or NaN value there, else 0.
        """
        cdef DTYPE_t v_ = nan
        cdef DTYPE_t v
        cdef SIZE_t i
        if end - start <= 1:
            return True
        for i in range(start, end):
            v = self.data[self.indices[i], col]
            if isinf(v) or isnan(v):
                return -1
            if v_ == v:
                continue
            if isinf(v_) or isnan(v_):
                v_ = v
            else:
                return False
        return True

    cpdef DTYPE_t compute_best_split(self, SIZE_t start, SIZE_t end):
        """
        Find the best split of the samples ``start`` to ``end`` of :attr:`indices` over
        every feature, and sort that range by the variable of the best split.

        :return: The impurity improvement of the best split, negative infinity if none
            is admissible. Its position is :attr:`best_split_pos`.
        """
        self.start = start
        self.end = end

        cdef SIZE_t n_samples = end - start
        cdef SIZE_t[::1] impurity_rows = self.indices[self.start:self.end]

        if self.has_numeric_vars():
            self.variances_total[:] = 0
            sq_sum_at(self.data, impurity_rows, self.numeric_vars, result=self.sq_sums_total)
            sum_at(self.data, impurity_rows, self.numeric_vars, result=self.sums_total)
            variances(self.sq_sums_total, self.sums_total, n_samples, result=self.variances_total)

            # numeric targets within their maximum variances need no split
            if not self.check_max_variances(self.variances_total):
                if not self.has_symbolic_vars():
                    return ninf

        if self.has_symbolic_vars():
            bincount(self.data, impurity_rows, self.symbolic_vars, result=self.symbols_total)
            self.gini_impurity(self.symbols_total, n_samples, self.gini_impurities)

        cdef int symbolic = 0
        cdef DTYPE_t impurity_improvement
        cdef SIZE_t variable
        cdef SIZE_t split_pos

        self.index_buffer[:n_samples] = self.indices[self.start:self.end]
        self.max_impurity_improvement = ninf

        # the position of the variable in self.features, whose symbolic features follow the numeric ones
        cdef SIZE_t feat_idx
        cdef SIZE_t n_numeric_features = self.numeric_features.shape[0]
        cdef int best_is_symbolic = 0

        for feat_idx in range(self.n_features):
            variable = self.features[feat_idx]
            symbolic = feat_idx >= n_numeric_features
            split_pos = -1

            impurity_improvement = self.evaluate_variable(
                variable,
                symbolic,
                self.variances_total if self.has_numeric_vars() else None,
                self.index_buffer,
                &split_pos,
            )

            if (
                impurity_improvement > self.max_impurity_improvement
                and impurity_improvement >= self.min_improvements[feat_idx]
            ):
                self.max_impurity_improvement = impurity_improvement
                self.best_var = variable
                best_is_symbolic = symbolic
                self.best_split_pos = split_pos
                self.indices[self.start:self.end] = self.index_buffer[:n_samples]

        if not isinf(self.max_impurity_improvement) and best_is_symbolic:
            self.move_best_values_to_front(
                self.best_var,
                self.data[self.indices[start + self.best_split_pos], self.best_var],
                &self.best_split_pos
            )

        return self.max_impurity_improvement

    cdef void move_best_values_to_front(
            self,
            SIZE_t var_idx,
            DTYPE_t value,
            SIZE_t* split_pos
    ) noexcept nogil:
        """
        Move the samples whose variable ``var_idx`` equals ``value`` to the front of the
        evaluated range, and point ``split_pos`` at the last of them.
        """
        cdef SIZE_t n_samples = self.end - self.start
        cdef SIZE_t j
        cdef DTYPE_t v
        split_pos[0] = -1
        for j in range(n_samples):
            v = self.data[self.indices[self.start + j], var_idx]
            if v == value:
                v = -1
                split_pos[0] += 1
            self.feat[j] = v
        sort(&self.feat[0], &self.indices[self.start], n_samples)

    cdef DTYPE_t evaluate_variable(
            Impurity self,
            SIZE_t var_idx,
            int symbolic,
            DTYPE_t[::1] variances_total,
            SIZE_t[::1] index_buffer,
            SIZE_t* best_split_pos,
    ) noexcept nogil:
        """
        Find the best split on the variable in column ``var_idx``, sorting
        ``index_buffer`` by it.

        :return: The impurity improvement of that split, negative infinity if none is
            admissible. Its position is written to ``best_split_pos``.
        """
        cdef DTYPE_t[:, ::1] data = self.data
        cdef DTYPE_t[::1] f = self.feat
        cdef DTYPE_t max_impurity_improvement = ninf
        cdef SIZE_t start = self.start, end = self.end
        cdef SIZE_t n_samples = end - start

        cdef SIZE_t i, j
        for j in range(n_samples):
            f[j] = data[index_buffer[j], var_idx]
        sort(&f[0], &index_buffer[0], n_samples)

        cdef int numeric = not symbolic

        cdef SIZE_t is_constant = self.col_is_constant(start, end, var_idx)
        if is_constant == 1 or is_constant == -1:
            return ninf

        # whether the statistics of the numeric and of the symbolic targets are kept
        cdef SIZE_t numeric_statistics = self.has_numeric_vars(var_idx)
        cdef SIZE_t symbolic_statistics = self.has_symbolic_vars()

        # the statistics right of the split are the totals minus those left of it
        if numeric_statistics:
            self.sums_left[...] = 0
            self.sq_sums_left[...] = 0

        if symbolic_statistics:
            self.symbols_left[...] = 0

        # the samples left and right of the split since the statistics last started over
        cdef SIZE_t samples_left = 0, samples_right

        # the samples left and right of the split in the whole evaluated range
        cdef SIZE_t total_left = 0, total_right
        cdef DTYPE_t impurity_improvement = 0.
        cdef SIZE_t sample_idx
        cdef int last_iter

        # the dependent targets that carry reducible impurity weigh the numeric against
        # the symbolic score
        cdef SIZE_t[::1] num_dep_row = self.numeric_dependency_matrix[var_idx, :]
        cdef SIZE_t[::1] sym_dep_row = self.symbolic_dependency_matrix[var_idx, :]
        cdef SIZE_t n_num_active = 0
        cdef SIZE_t n_sym_active = 0
        cdef SIZE_t dep_idx

        # the number of dependent numeric and symbolic targets, before the ending -1
        cdef SIZE_t n_num_deps = 0, n_sym_deps = 0
        while n_num_deps < num_dep_row.shape[0] and num_dep_row[n_num_deps] != -1:
            n_num_deps += 1
        while n_sym_deps < sym_dep_row.shape[0] and sym_dep_row[n_sym_deps] != -1:
            n_sym_deps += 1

        if variances_total is not None:
            for j in range(num_dep_row.shape[0]):
                dep_idx = num_dep_row[j]
                if dep_idx == -1:
                    break
                if variances_total[dep_idx] > 0:
                    n_num_active += 1

        if self.has_symbolic_vars():
            for j in range(sym_dep_row.shape[0]):
                dep_idx = sym_dep_row[j]
                if dep_idx == -1:
                    break
                if self.gini_impurities[dep_idx] != 0:
                    n_sym_active += 1

        cdef DTYPE_t w_num_local = 0.
        if n_num_active + n_sym_active > 0:
            w_num_local = <DTYPE_t> n_num_active / <DTYPE_t> (n_num_active + n_sym_active)

        cdef DTYPE_t sym_score
        cdef DTYPE_t sym_sum
        cdef DTYPE_t imp_orig
        cdef DTYPE_t g_p, g_l = 0, g_r = 0
        cdef int subsequent_equal, admissible

        for split_pos in range(n_samples):
            sample_idx = index_buffer[split_pos]

            last_iter = (symbolic and split_pos == n_samples - 1
                         or numeric and split_pos == n_samples - 2)

            total_left += 1
            total_right = n_samples - total_left

            samples_left += 1

            if numeric_statistics:
                self.update_numeric_stats_with_dependencies(sample_idx, &num_dep_row[0], n_num_deps)

            if symbolic_statistics:
                self.update_symbolic_stats_with_dependencies(sample_idx, &sym_dep_row[0], n_sym_deps)

            # move on to the next distinct value before evaluating a split; f holds the
            # values in the order of index_buffer
            if numeric or not last_iter and symbolic:
                subsequent_equal = f[split_pos] == f[split_pos + 1]
                if subsequent_equal:
                    if numeric and last_iter:
                        break
                    if not last_iter:
                        continue

            impurity_improvement = ninf
            samples_right = n_samples - samples_left

            # a side with fewer than min_samples_leaf samples makes the split inadmissible
            admissible = (
                total_left >= self.min_samples_leaf and total_right >= self.min_samples_leaf
            )
            if admissible:
                impurity_improvement = 0.

            if admissible and n_num_active > 0:
                impurity_improvement += self.variance_improvement(
                    &num_dep_row[0], n_num_deps, samples_left, samples_right
                ) * w_num_local

            if admissible and n_sym_active > 0:
                sym_sum = 0.
                for j in range(n_sym_deps):
                    dep_idx = sym_dep_row[j]
                    g_p = self.gini_impurities[dep_idx]
                    # a pure parent has nothing to reduce, whether inverted or not
                    if g_p == 0:
                        continue
                    self.split_gini_impurities(dep_idx, samples_left, samples_right, &g_l, &g_r)
                    imp_orig = compute_gini_improvement(g_p, g_l, g_r, samples_left, samples_right)
                    if self.invert_impurity[dep_idx]:
                        sym_sum += 1.0 - imp_orig
                    else:
                        sym_sum += imp_orig

                sym_score = sym_sum / <DTYPE_t> n_sym_active
                impurity_improvement += sym_score * (1.0 - w_num_local)

            # a symbolic split separates one value from all others, so the statistics
            # start over for the next value
            if symbolic:
                if symbolic_statistics:
                    self.symbols_left[...] = 0
                    samples_left = 0

                if numeric_statistics:
                    self.sums_left[...] = 0
                    self.sq_sums_left[...] = 0

            if impurity_improvement > max_impurity_improvement:
                max_impurity_improvement = impurity_improvement
                best_split_pos[0] = split_pos

            if last_iter:
                break

            # the right side only shrinks, so no later split is admissible once it is too
            # small; the last value of a symbolic variable leaves it empty
            if total_right < self.min_samples_leaf:
                break
            if symbolic and self.min_samples_leaf > 0 and f[split_pos + 1] == f[n_samples - 1]:
                break

        return max_impurity_improvement

    cdef inline DTYPE_t variance_improvement(
            Impurity self,
            SIZE_t* dependent_columns,
            SIZE_t n_dependent_columns,
            SIZE_t samples_left,
            SIZE_t samples_right,
    ) noexcept nogil:
        """
        The mean relative variance reduction of the split over the
        ``n_dependent_columns`` dependent numeric targets, in [0, 1] for non-empty sides.

        The variances are biased, which coincides with the mean squared error, the actual
        optimization target, as in scikit-learn's ``_criterion.pyx``. Fewer than two
        samples have variance zero.
        """
        cdef SIZE_t j, i
        cdef DTYPE_t variance_impr = 0
        cdef DTYPE_t n_samples = <DTYPE_t> samples_left + samples_right
        cdef DTYPE_t divisor = 0
        cdef DTYPE_t variance_left, variance_right, sum_right

        for j in range(n_dependent_columns):
            i = dependent_columns[j]

            # a target without parent variance has nothing to reduce, and dividing by it
            # would blow up the ratio
            if self.variances_total[i] <= 0:
                continue

            variance_left = 0
            if samples_left > 1:
                variance_left = (
                    self.sq_sums_left[i]
                    - self.sums_left[i] * self.sums_left[i] / <DTYPE_t> samples_left
                ) / <DTYPE_t> samples_left

            variance_right = 0
            if samples_right > 1:
                sum_right = self.sums_total[i] - self.sums_left[i]
                variance_right = (
                    (self.sq_sums_total[i] - self.sq_sums_left[i])
                    - sum_right * sum_right / <DTYPE_t> samples_right
                ) / <DTYPE_t> samples_right

            variance_impr = (
                variance_impr * divisor + (
                    self.variances_total[i] -
                    (
                        variance_left * <DTYPE_t> samples_left
                        + variance_right * <DTYPE_t> samples_right
                    ) / n_samples
                ) / self.variances_total[i]
            ) / (divisor + 1)
            divisor += 1

        return variance_impr

    cdef inline void split_gini_impurities(
            Impurity self,
            SIZE_t target,
            SIZE_t samples_left,
            SIZE_t samples_right,
            DTYPE_t* gini_left,
            DTYPE_t* gini_right,
    ) noexcept nogil:
        """
        Write the raw ``ΣP(c)² − 1`` of symbolic target ``target`` left and right of the
        split into ``gini_left`` and ``gini_right``, as :meth:`gini_impurity` does.
        """
        cdef SIZE_t value, count_left, count_right
        cdef SIZE_t present_left = 0, present_right = 0
        cdef DTYPE_t sum_sq_left = 0, sum_sq_right = 0

        for value in range(self.symbols[target]):
            count_left = self.symbols_left[value, target]
            count_right = self.symbols_total[value, target] - count_left
            if count_left > 0:
                present_left += 1
            if count_right > 0:
                present_right += 1
            sum_sq_left += <DTYPE_t> count_left * count_left
            sum_sq_right += <DTYPE_t> count_right * count_right

        gini_left[0] = 0
        if self.symbols[target] != 1 and present_left > 1 and samples_left > 0:
            gini_left[0] = sum_sq_left / <DTYPE_t> (samples_left * samples_left) - 1.0
        gini_right[0] = 0
        if self.symbols[target] != 1 and present_right > 1 and samples_right > 0:
            gini_right[0] = sum_sq_right / <DTYPE_t> (samples_right * samples_right) - 1.0

    cdef inline void update_numeric_stats_with_dependencies(
            Impurity self,
            SIZE_t sample_idx,
            SIZE_t* dependent_columns,
            SIZE_t n_dependent_columns
    ) noexcept nogil:
        """
        Move sample ``sample_idx`` to the left of the split in the statistics of the
        ``n_dependent_columns`` dependent numeric targets.
        """
        cdef SIZE_t i, dep_var
        cdef DTYPE_t y

        for i in range(n_dependent_columns):
            dep_var = dependent_columns[i]

            y = self.data[sample_idx, self.numeric_vars[dep_var]]
            self.sums_left[dep_var] += y
            self.sq_sums_left[dep_var] += y * y

    cdef inline void update_symbolic_stats_with_dependencies(
            Impurity self,
            SIZE_t sample_idx,
            SIZE_t* dependent_columns,
            SIZE_t n_dependent_columns
    ) noexcept nogil:
        """
        Move sample ``sample_idx`` to the left of the split in the histograms of the
        ``n_dependent_columns`` dependent symbolic targets.
        """
        cdef SIZE_t i, validx, dep_var
        for i in range(n_dependent_columns):
            dep_var = dependent_columns[i]
            validx = <SIZE_t> self.data[sample_idx, self.symbolic_vars[dep_var]]
            self.symbols_left[validx, dep_var] += 1
