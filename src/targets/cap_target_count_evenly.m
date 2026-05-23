function [K_out, V_out, Type_out] = cap_target_count_evenly(K, V, Type, max_targets)
    if ~isfinite(max_targets) || max_targets <= 0 || numel(K) <= max_targets
        K_out = K;
        V_out = V;
        Type_out = Type;
        return;
    end

    keep_idx = evenly_spaced_indices(numel(K), round(max_targets));
    K_out = K(keep_idx);
    V_out = V(keep_idx);
    Type_out = Type(keep_idx);
end
