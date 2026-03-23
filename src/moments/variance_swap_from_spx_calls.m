function VS = variance_swap_from_spx_calls(K, C_undisc, F, T)
% Gives the spx-side log-contract quantities
K = K(:); C_undisc = C_undisc(:);
Kp = K(K < F);
Cp = C_undisc(K < F) - (F - Kp);  % convert to undiscounted puts
Kc = K(K >= F);
Cc = C_undisc(K >= F);
VS = (2/T) * (trapz(Kp, Cp ./ max(Kp.^2,1e-12)) + trapz(Kc, Cc ./ max(Kc.^2,1e-12)));
end
