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
"""Tests for the Fisher-Snedecor distribution."""

import numpy as np
from scipy import stats as sp_stats

import tensorflow.compat.v2 as tf

from tensorflow_probability.python.distributions import fisher_snedecor
from tensorflow_probability.python.internal import test_util


@test_util.test_all_tf_execution_regimes
class FisherSnedecorTest(test_util.TestCase):

  def testBroadcast(self):
    df1 = np.array([[1.5], [10.]])
    df2 = np.array([5., 7., 20.])
    dist = fisher_snedecor.FisherSnedecor(df1, df2, validate_args=True)
    ref = sp_stats.f(df1, df2)
    x = np.array([.01, .5, 1., 30.])[:, None, None]
    self.assertEqual(tf.float64, dist.dtype)
    self.assertEqual(tf.TensorShape([2, 3]), dist.batch_shape)
    self.assertEqual(tf.TensorShape([]), dist.event_shape)
    self.assertAllEqual([2, 3], self.evaluate(dist.batch_shape_tensor()))
    self.assertAllEqual([], self.evaluate(dist.event_shape_tensor()))
    for actual, expected in [
        (dist.log_prob(x), ref.logpdf(x)),
        (dist.cdf(x), ref.cdf(x)),
        (dist.survival_function(x), ref.sf(x)),
        (dist.mean(), ref.mean()),
        (dist.variance(), ref.var()),
        (dist.entropy(), ref.entropy())]:
      self.assertAllClose(expected, self.evaluate(actual), rtol=1e-6, atol=1e-9)

  def testQuantile(self):
    p = np.array([0., 1e-5, .2, .5, .9, .99999, 1.])[:, None]
    df1 = np.array([1., 5.])
    dist = fisher_snedecor.FisherSnedecor(df1, 8.)
    self.assertAllClose(sp_stats.f.ppf(p, df1, 8.),
                        self.evaluate(dist.quantile(p)), rtol=1e-6, atol=1e-12)

  def testTails(self):
    # For F(2, 2), the survival function is exactly 1 / (1 + x).
    dist = fisher_snedecor.FisherSnedecor(2., 2.)
    self.assertAllClose(1e-12, self.evaluate(dist.survival_function(1e12)),
                        rtol=1e-5, atol=0.)
    self.assertAllClose(1e-12, self.evaluate(dist.cdf(1e-12)),
                        rtol=1e-5, atol=0.)
    heavy = fisher_snedecor.FisherSnedecor(5., .2)
    self.assertAllClose(sp_stats.f.cdf(1e10, 5., .2),
                        self.evaluate(heavy.cdf(1e10)), rtol=1e-5)

  def testSupportAndMode(self):
    dist = fisher_snedecor.FisherSnedecor([1., 2., 4.], 8.)
    self.assertAllClose([np.inf, 1., 0.], self.evaluate(dist.prob(0.)))
    self.assertAllClose([0., 0., .4], self.evaluate(dist.mode()))
    self.assertAllEqual([0.] * 3, self.evaluate(dist.prob(-1.)))
    self.assertAllEqual([0.] * 3, self.evaluate(dist.cdf(-1.)))
    self.assertAllEqual([0.] * 3, self.evaluate(dist.prob(np.inf)))
    self.assertAllEqual([1.] * 3, self.evaluate(dist.cdf(np.inf)))
    bijector = dist.experimental_default_event_space_bijector()
    self.assertAllGreater(self.evaluate(bijector.forward([-2., 0., 2.])), 0.)

  def testUndefinedMoments(self):
    dist = fisher_snedecor.FisherSnedecor(3., [1., 2., 3., 4., 6.])
    self.assertAllClose([np.nan, np.nan, 3., 2., 1.5],
                        self.evaluate(dist.mean()))
    self.assertAllClose([np.nan, np.nan, np.nan, np.nan, 5.25],
                        self.evaluate(dist.variance()))
    dist = fisher_snedecor.FisherSnedecor(3., 2., allow_nan_stats=False)
    with self.assertRaisesOpError('Mean requires df2'):
      self.evaluate(dist.mean())
    with self.assertRaisesOpError('Variance requires df2'):
      self.evaluate(dist.variance())
    valid = fisher_snedecor.FisherSnedecor(3., 6., allow_nan_stats=False)
    self.assertAllClose([1.5, 5.25],
                        self.evaluate([valid.mean(), valid.variance()]))

  def testValidation(self):
    for df1, df2 in [(0., 3.), (2., -1.)]:
      with self.assertRaisesOpError('must be positive'):
        dist = fisher_snedecor.FisherSnedecor(df1, df2, validate_args=True)
        self.evaluate(dist.log_prob(1.))
    dist = fisher_snedecor.FisherSnedecor(2., 3., validate_args=True)
    with self.assertRaisesOpError('Sample must be non-negative'):
      self.evaluate(dist.log_prob(-1.))

  @test_util.tf_tape_safety_test
  def testMutableParameters(self):
    df1, df2 = tf.Variable(4.), tf.Variable(8.)
    dist = fisher_snedecor.FisherSnedecor(df1, df2, validate_args=True)
    self.evaluate([df1.initializer, df2.initializer])
    with tf.GradientTape() as tape:
      loss = dist.log_prob(.75)
    grads = tape.gradient(loss, [df1, df2])
    self.assertAllFinite(self.evaluate(grads))
    with self.assertRaisesOpError('df2 must be positive'):
      with tf.control_dependencies([df2.assign(-1.)]):
        self.evaluate(dist.mean())

  def testSamples(self):
    df1 = np.array([[2.], [8.]], dtype=np.float32)
    df2 = np.array([6., 12.], dtype=np.float32)
    dist = fisher_snedecor.FisherSnedecor(df1, df2)
    samples = self.evaluate(dist.sample(20000, seed=test_util.test_seed()))
    self.assertEqual((20000, 2, 2), samples.shape)
    self.assertAllGreater(samples, 0.)
    self.assertAllClose(sp_stats.f.cdf(1., df1, df2),
                        np.mean(samples <= 1., axis=0), atol=.02)


if __name__ == '__main__':
  test_util.main()
