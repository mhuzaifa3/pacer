using Pacer.Core;

namespace Pacer.Tests;

public sealed class ServiceTimeEstimatorTests
{
    [Fact]
    public void AnUnmeasuredEstimatorPredictsNoWait()
    {
        var estimator = new ServiceTimeEstimator();
        Assert.Equal(TimeSpan.Zero, estimator.EstimatedWait(1000));
    }

    [Fact]
    public void BatchLatencyBecomesAPerRowCost()
    {
        var estimator = new ServiceTimeEstimator();
        estimator.Record(TimeSpan.FromMilliseconds(32), batchSize: 32);

        Assert.Equal(1.0, estimator.PerRowMs, precision: 6);
        Assert.Equal(100.0, estimator.EstimatedWait(100).TotalMilliseconds, precision: 6);
    }

    [Fact]
    public void TheEstimateFollowsASustainedShiftWithoutChasingOneSample()
    {
        var estimator = new ServiceTimeEstimator();
        estimator.Record(TimeSpan.FromMilliseconds(32), 32);

        estimator.Record(TimeSpan.FromMilliseconds(3200), 32);
        Assert.InRange(estimator.PerRowMs, 1.0, 11.0);

        for (var i = 0; i < 500; i++) estimator.Record(TimeSpan.FromMilliseconds(64), 32);
        Assert.Equal(2.0, estimator.PerRowMs, precision: 3);
    }

    [Fact]
    public void AnEmptyBatchLeavesTheEstimateAlone()
    {
        var estimator = new ServiceTimeEstimator();
        estimator.Record(TimeSpan.FromMilliseconds(32), 32);
        estimator.Record(TimeSpan.FromMilliseconds(999), 0);

        Assert.Equal(1.0, estimator.PerRowMs, precision: 6);
    }
}
