# Copyright 2026 The TensorFlow Probability Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""The Fisher-Snedecor F distribution."""

import numpy as np
import tensorflow.compat.v2 as tf

from tensorflow_probability.python.bijectors import softplus as softplus_bijector
from tensorflow_probability.python.distributions import distribution
from tensorflow_probability.python.distributions import sigmoid_beta
from tensorflow_probability.python.internal import assert_util
from tensorflow_probability.python.internal import dtype_util
from tensorflow_probability.python.internal import parameter_properties
from tensorflow_probability.python.internal import reparameterization
from tensorflow_probability.python.internal import tensor_util
from tensorflow_probability.python.math import special

__all__ = ['FisherSnedecor']


class FisherSnedecor(distribution.AutoCompositeTensorDistribution):
  """F distribution with numerator and denominator degrees of freedom.

  For independent chi-squared random variables `U` and `V` with `df1` and
  `df2` degrees of freedom, `(U / df1) / (V / df2)` has this distribution.
  Writing `a = df1 / 2` and `b = df2 / 2`, the density for `x > 0` is

  ```none
  p(x) = (a / b)**a * x**(a - 1) / (B(a, b) * (1 + a * x / b)**(a + b))
  ```

  where `B` is the beta function. The mean exists for `df2 > 2` and the
  variance exists for `df2 > 4`. The mode is at zero when `df1 <= 2`.

  #### Examples

  ```python
  tfd = tfp.distributions
  f = tfd.FisherSnedecor(df1=5., df2=10.)
  f.survival_function(3.)  # Probability of exceeding 3.
  f.sample(100)  # Shape [100].
  ```

  """

  def __init__(self,
               df1,
               df2,
               validate_args=False,
               allow_nan_stats=True,
               name='FisherSnedecor'):
    """Constructs a batch of F distributions.

    Args:
      df1: Positive floating-point `Tensor` of numerator degrees of freedom.
      df2: Positive floating-point `Tensor` of denominator degrees of freedom,
        broadcastable with `df1`.
      validate_args: Python `bool`. If true, check parameters and samples.
      allow_nan_stats: Python `bool`. If true, return `NaN` for undefined
        moments. Otherwise raise an error.
      name: Python `str` prefix for operations created by this distribution.
    """
    parameters = dict(locals())
    with tf.name_scope(name) as name:
      dtype = dtype_util.common_dtype([df1, df2], dtype_hint=tf.float32)
      self._df1 = tensor_util.convert_nonref_to_tensor(
          df1, dtype=dtype, name='df1')
      self._df2 = tensor_util.convert_nonref_to_tensor(
          df2, dtype=dtype, name='df2')
    super().__init__(
        dtype=dtype,
        reparameterization_type=reparameterization.FULLY_REPARAMETERIZED,
        validate_args=validate_args,
        allow_nan_stats=allow_nan_stats,
        parameters=parameters,
        name=name)

  @classmethod
  def _parameter_properties(cls, dtype, num_classes=None):
    return {
        key: parameter_properties.ParameterProperties(
            default_constraining_bijector_fn=lambda: softplus_bijector.Softplus(
                low=dtype_util.eps(dtype)))
        for key in ('df1', 'df2')
    }

  @property
  def df1(self):
    """Numerator degrees of freedom."""
    return self._df1

  @property
  def df2(self):
    """Denominator degrees of freedom."""
    return self._df2

  def _event_shape(self):
    return tf.TensorShape([])

  def _event_shape_tensor(self):
    return tf.constant([], dtype=tf.int32)

  def _default_event_space_bijector(self):
    return softplus_bijector.Softplus(validate_args=self.validate_args)

  def _sample_n(self, n, seed=None):
    # SigmoidBeta samples the log ratio of two independent unit-rate Gammas.
    a = self.df1 / 2.
    b = self.df2 / 2.
    log_ratio = sigmoid_beta.SigmoidBeta(a, b).sample(n, seed=seed)
    return tf.exp(log_ratio + tf.math.log(b) - tf.math.log(a))

  def _log_prob(self, x):
    a = self.df1 / 2.
    b = self.df2 / 2.
    log_scale = tf.math.log(a) - tf.math.log(b)
    # Work in log odds to avoid overflowing df1 * x. At x = 0 and df1 = 2
    # the first log-sigmoid has coefficient zero and the density is finite.
    z = tf.math.log(tf.maximum(x, 0.)) + log_scale
    log_y = tf.where(tf.equal(a, 1.) & tf.equal(x, 0.), tf.zeros_like(z),
                     -tf.math.softplus(-z))
    result = ((a - 1.) * log_y - (b + 1.) * tf.math.softplus(z)
              + log_scale - special.lbeta(a, b))
    return tf.where(x < 0., tf.constant(-np.inf, self.dtype), result)

  def _beta_integral(self, x, survival):
    a = self.df1 / 2.
    b = self.df2 / 2.
    z = tf.math.log(tf.maximum(x, 0.)) + tf.math.log(a) - tf.math.log(b)
    # Integrate at the smaller argument so sigmoid(z) cannot round to one
    # while a heavy tail still carries appreciable probability.
    reflect = z > 0.
    integral = special.betainc(
        tf.where(reflect, b, a), tf.where(reflect, a, b),
        tf.math.sigmoid(tf.where(reflect, -z, z)))
    return tf.where(tf.equal(reflect, survival), integral, 1. - integral)

  def _cdf(self, x):
    return self._beta_integral(x, survival=False)

  def _survival_function(self, x):
    return self._beta_integral(x, survival=True)

  def _quantile(self, p):
    a = self.df1 / 2.
    b = self.df2 / 2.
    # Invert the complementary probability separately to avoid subtracting
    # a beta quantile close to one from one.
    y = special.betaincinv(a, b, p)
    complement = special.betaincinv(b, a, 1. - p)
    return (b / a) * y / complement

  def _entropy(self):
    a = self.df1 / 2.
    b = self.df2 / 2.
    return (special.lbeta(a, b) + tf.math.log(b) - tf.math.log(a)
            - (a - 1.) * tf.math.digamma(a) - (b + 1.) * tf.math.digamma(b)
            + (a + b) * tf.math.digamma(a + b))

  def _mode(self):
    df1 = tf.convert_to_tensor(self.df1)
    df2 = tf.convert_to_tensor(self.df2)
    return tf.maximum(1. - 2. / df1, 0.) * (df2 / (df2 + 2.))

  def _mean(self):
    df2 = tf.convert_to_tensor(self.df2)
    mean = df2 / tf.where(df2 > 2., df2 - 2., tf.ones_like(df2))
    mean = tf.broadcast_to(mean, self._batch_shape_tensor(df2=df2))
    if self.allow_nan_stats:
      return tf.where(df2 > 2., mean, tf.constant(np.nan, self.dtype))
    with tf.control_dependencies([
        assert_util.assert_greater(df2, tf.constant(2., self.dtype),
                                   message='Mean requires df2 > 2')]):
      return tf.identity(mean)

  def _variance(self):
    df1 = tf.convert_to_tensor(self.df1)
    df2 = tf.convert_to_tensor(self.df2)
    safe_df2 = tf.where(df2 > 4., df2, tf.ones_like(df2) * 5.)
    variance = (2. * tf.square(safe_df2 / (safe_df2 - 2.))
                * (1. + (safe_df2 - 2.) / df1) / (safe_df2 - 4.))
    if self.allow_nan_stats:
      return tf.where(df2 > 4., variance, tf.constant(np.nan, self.dtype))
    with tf.control_dependencies([
        assert_util.assert_greater(df2, tf.constant(4., self.dtype),
                                   message='Variance requires df2 > 4')]):
      return tf.identity(variance)

  def _parameter_control_dependencies(self, is_init):
    if not self.validate_args:
      return []
    return [
        assert_util.assert_positive(value, message=f'{key} must be positive')
        for key, value in [('df1', self.df1), ('df2', self.df2)]
        if is_init != tensor_util.is_ref(value)
    ]

  def _sample_control_dependencies(self, x):
    if not self.validate_args:
      return []
    return [assert_util.assert_non_negative(
        x, message='Sample must be non-negative.')]
