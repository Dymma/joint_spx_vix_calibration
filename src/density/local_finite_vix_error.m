function err = local_finite_vix_error(lam, xgrid_pts, q_base, K_dec, mean_target, finite_second_target)
    q_tilt = local_apply_tilt(lam, xgrid_pts, q_base);
    x_dec = xgrid_pts(:) / 100;
    mean_val = trapz(xgrid_pts, x_dec .* q_tilt);
    C_dec = density_vix_call_prices_decimal(xgrid_pts, q_tilt, K_dec);
    finite_second_val = finite_vix_second_moment(K_dec, C_dec, mean_target);
    err = [mean_val - mean_target; finite_second_val - finite_second_target];
end
