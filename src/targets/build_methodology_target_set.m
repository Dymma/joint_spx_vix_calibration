function targets = build_methodology_target_set( ...
    K1, V1, OptType1, F1, DF1, ...
    KV_points, VVIX, Fvix_points, DFvix, ...
    K2, V2, OptType2, F2, DF2, cfg)

    targets = struct();
    targets.F1 = F1;
    targets.FV = Fvix_points / 100;
    targets.spx_strike_step = cfg.spx_strike_step;
    targets.max_spx_targets = getfield_with_default(cfg, 'max_spx_targets', NaN);
    targets.vix_strike_step = getfield_with_default(cfg, 'vix_strike_step', NaN);
    targets.vix_max_strike = getfield_with_default(cfg, 'vix_max_strike', NaN);
    targets.max_vix_targets = getfield_with_default(cfg, 'max_vix_targets', NaN);
    targets.vix_include_lowest_above_future = getfield_with_default(cfg, 'vix_include_lowest_above_future', false);

    [C1_all, Type1_all] = mixed_to_undisc_otm_prices(K1, V1, OptType1, F1, DF1);
    keep1 = isfinite(K1(:)) & isfinite(C1_all(:)) & C1_all(:) >= 0;
    keep1 = keep1 & is_literature_spx_strike(K1(:), cfg.spx_strike_step);
    targets.K1 = K1(keep1);
    targets.C1 = C1_all(keep1);
    targets.Type1 = Type1_all(keep1);
    [targets.K1, ord1] = sort(targets.K1(:));
    targets.C1 = targets.C1(ord1);
    targets.Type1 = targets.Type1(ord1);
    [targets.K1, targets.C1, targets.Type1] = cap_target_count_around_anchor( ...
        targets.K1, targets.C1, targets.Type1, getfield_with_default(cfg, 'max_spx_targets', NaN), F1);

    KV_points = KV_points(:);
    CV_all = VVIX(:) ./ DFvix;
    keepV_base = isfinite(KV_points) & isfinite(CV_all) & CV_all > 0;
    keepV = keepV_base;
    if getfield_with_default(cfg, 'vix_use_even_or_5_strikes', false)
        keepV = keepV & is_literature_vix_strike(KV_points);
    elseif isfinite(getfield_with_default(cfg, 'vix_strike_step', NaN))
        keepV = keepV & is_literature_spx_strike(KV_points, cfg.vix_strike_step);
    end
    if isfinite(getfield_with_default(cfg, 'vix_max_strike', NaN))
        keepV = keepV & KV_points <= cfg.vix_max_strike;
    end
    if getfield_with_default(cfg, 'vix_include_lowest_above_future', false)
        atm_candidates = find(keepV_base & KV_points >= Fvix_points);
        if ~isempty(atm_candidates)
            [~, nearest_pos] = min(KV_points(atm_candidates) - Fvix_points);
            keepV(atm_candidates(nearest_pos)) = true;
        end
    end
    targets.KV = KV_points(keepV) / 100;
    targets.CV = CV_all(keepV) / 100;
    [targets.KV, ordV] = sort(targets.KV(:));
    targets.CV = targets.CV(ordV);
    [targets.KV, targets.CV] = cap_numeric_targets_around_anchor( ...
        targets.KV, targets.CV, getfield_with_default(cfg, 'max_vix_targets', NaN), Fvix_points / 100);

    [C2_all, Type2_all] = mixed_to_undisc_otm_prices(K2, V2, OptType2, F2, DF2);
    keep2 = isfinite(K2(:)) & isfinite(C2_all(:)) & C2_all(:) >= 0;
    keep2 = keep2 & is_literature_spx_strike(K2(:), cfg.spx_strike_step);
    targets.K2 = K2(keep2);
    targets.C2 = C2_all(keep2);
    targets.Type2 = Type2_all(keep2);
    [targets.K2, ord2] = sort(targets.K2(:));
    targets.C2 = targets.C2(ord2);
    targets.Type2 = targets.Type2(ord2);
    [targets.K2, targets.C2, targets.Type2] = cap_target_count_around_anchor( ...
        targets.K2, targets.C2, targets.Type2, getfield_with_default(cfg, 'max_spx_targets', NaN), F2);

    if isempty(targets.K1) || isempty(targets.KV) || isempty(targets.K2)
        error('Methodology target selection produced an empty target set.');
    end
end

% Aux Functions

function keep = is_literature_spx_strike(K, step)
    keep = abs(K ./ step - round(K ./ step)) < 1e-10;
end

function keep = is_literature_vix_strike(K_points)
    keep = abs(K_points ./ 2 - round(K_points ./ 2)) < 1e-10 | ...
           abs(K_points ./ 5 - round(K_points ./ 5)) < 1e-10;
end

function [K_out, V_out, Type_out] = cap_target_count_around_anchor(K, V, Type, max_targets, anchor)
    if ~isfinite(max_targets) || max_targets <= 0 || numel(K) <= max_targets
        K_out = K;
        V_out = V;
        Type_out = Type;
        return;
    end

    keep_idx = anchored_sparse_indices(K, round(max_targets), anchor);
    K_out = K(keep_idx);
    V_out = V(keep_idx);
    Type_out = Type(keep_idx);
end

function [K_out, V_out] = cap_numeric_targets_around_anchor(K, V, max_targets, anchor)
    if ~isfinite(max_targets) || max_targets <= 0 || numel(K) <= max_targets
        K_out = K;
        V_out = V;
        return;
    end

    keep_idx = anchored_sparse_indices(K, round(max_targets), anchor);
    K_out = K(keep_idx);
    V_out = V(keep_idx);
end

function idx = anchored_sparse_indices(K, max_targets, anchor)
    n = numel(K);
    max_targets = max(1, min(n, max_targets));
    K = K(:);

    [~, anchor_idx] = min(abs(K - anchor));
    n_left = floor((max_targets - 1) / 2);
    n_right = max_targets - 1 - n_left;

    left_idx = round(linspace(1, anchor_idx, min(anchor_idx, n_left + 1)));
    right_idx = round(linspace(anchor_idx, n, min(n - anchor_idx + 1, n_right + 1)));
    idx = unique([left_idx(:); right_idx(:)], 'stable');

    if numel(idx) < max_targets
        missing = setdiff((1:n)', idx(:), 'stable');
        [~, ord] = sort(abs(K(missing) - anchor), 'ascend');
        fill_count = min(max_targets - numel(idx), numel(missing));
        idx = [idx(:); missing(ord(1:fill_count))];
    end

    idx = sort(idx(1:min(numel(idx), max_targets)));
end
