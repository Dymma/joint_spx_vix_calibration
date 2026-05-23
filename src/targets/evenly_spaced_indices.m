function idx = evenly_spaced_indices(n, max_targets)
    max_targets = max(1, min(n, max_targets));
    idx = unique(round(linspace(1, n, max_targets)), 'stable');

    % Rounding can collapse adjacent positions on small grids; fill any gap
    % from left to right so the cap is exact and deterministic.
    if numel(idx) < max_targets
        missing = setdiff(1:n, idx, 'stable');
        idx = sort([idx(:); missing(1:(max_targets - numel(idx)))']);
    end
end
