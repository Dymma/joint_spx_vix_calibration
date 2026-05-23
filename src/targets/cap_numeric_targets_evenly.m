function [K_out, V_out] = cap_numeric_targets_evenly(K, V, max_targets)
    if ~isfinite(max_targets) || max_targets <= 0 || numel(K) <= max_targets
        K_out = K;
        V_out = V;
        return;
    end

    keep_idx = evenly_spaced_indices(numel(K), round(max_targets));
    K_out = K(keep_idx);
    V_out = V(keep_idx);
end
