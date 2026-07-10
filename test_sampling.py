from src.imbalance import SamplingStrategyFactory


for strategy in SamplingStrategyFactory.available():
    config = SamplingStrategyFactory.create(strategy)

    print("=" * 40)
    print(config.strategy)
    print(config.description)
    print(config.sampler)
