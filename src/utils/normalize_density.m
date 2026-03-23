function q = normalize_density(x, q)
    q = q(:);
    x = x(:);
    q(~isfinite(q)) = 0;
    q = max(q, 0);
    z = trapz(x, q);
    if z <= 0
        error('normalize_density: density has zero mass.');
    end
    q = q / z;
end