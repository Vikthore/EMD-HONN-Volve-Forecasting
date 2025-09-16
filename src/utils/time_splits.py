def expanding_splits(n, n_splits=3, min_train_frac=0.6):
    assert 0 < min_train_frac < 1, 'min_train_frac must be (0,1)'
    min_train = int(n * min_train_frac)
    rem = n - min_train
    step = max(1, rem // (n_splits + 1))
    for k in range(n_splits):
        train_end = min_train + k*step
        val_end = train_end + step
        test_end = min(n, val_end + step)
        yield slice(0, train_end), slice(train_end, val_end), slice(val_end, test_end)
