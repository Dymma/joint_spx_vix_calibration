function sigma = bs_iv_call_local(S0, K, r, q, T, Cdisc)
if ~isfinite(Cdisc) || Cdisc <= 0, sigma = 0; return; end
DF = exp(-r*T);
intrinsic = max(S0*exp(-q*T) - K*DF, 0);
if Cdisc <= intrinsic + 1e-14, sigma = 1e-12; return; end
f = @(s) bs_price_local(S0,K,r,q,T,s) - Cdisc;
a = 1e-12; b = 5; fa = f(a); fb = f(b);
if fa*fb > 0
    b = 50; fb = f(b);
    if fa*fb > 0, sigma = NaN; return; end
end
for it = 1:100
    c = 0.5*(a+b); fc = f(c);
    if abs(fc) < 1e-12, sigma = c; return; end
    if fa*fc <= 0, b = c; fb = fc; else, a = c; fa = fc; end
end
sigma = 0.5*(a+b);
end
