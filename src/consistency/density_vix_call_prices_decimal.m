function C_dec = density_vix_call_prices_decimal(xgrid_pts, q_pts, K_dec)
    x_dec = xgrid_pts(:) / 100;
    q_pts = q_pts(:);
    K_dec = K_dec(:);

    C_dec = zeros(size(K_dec));
    for i = 1:numel(K_dec)
        C_dec(i) = trapz(xgrid_pts, max(x_dec - K_dec(i), 0) .* q_pts);
    end
end
