function EV2 = vix_second_moment_from_calls(Kp, Pp, Kc, Cc, FV)
% VIX_SECOND_MOMENT_FROM_CALLS
% Compute E[V^2] from OTM VIX puts and calls:
%
%   E[V^2] = F^2 + 2 ინტ P(K) dK + 2 ինտ C(K) dK
%
% Inputs:
%   Kp, Pp : OTM put strikes and undiscounted put prices
%   Kc, Cc : OTM call strikes and undiscounted call prices
%   FV     : VIX futures level in points
%
% Output:
%   EV2    : E[V^2] in decimal^2 units

    Kp = Kp(:);
    Pp = Pp(:);
    Kc = Kc(:);
    Cc = Cc(:);

    put_int  = 2 * trapz(Kp, Pp);
    call_int = 2 * trapz(Kc, Cc);

    EV2 = (FV.^2 + put_int + call_int) / 100^2;
end