function xgrid = make_common_grid(xprior, K, N, left_pad_frac, right_pad_frac)
    xprior = xprior(:);
    K = K(:);

    xmin = min([xprior; K]);
    xmax = max([xprior; K]);

    span = xmax - xmin;
    if span <= 0
        span = max(1, abs(xmax));
    end

    xmin = max(1e-8, xmin - left_pad_frac * span);
    xmax = xmax + right_pad_frac * span;

    xgrid = linspace(xmin, xmax, N)';
end