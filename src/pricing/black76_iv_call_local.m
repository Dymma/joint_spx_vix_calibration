function iv = black76_iv_call_local(F, K, T, C)
if ~isfinite(C) || C <= 0, iv = 0; return; end
intrinsic = max(F-K,0);
if C <= intrinsic + 1e-14, iv = 1e-12; return; end
f = @(s) black76_price_local(F,K,T,s) - C;
a = 1e-12; b = 5; fa = f(a); fb = f(b);
if fa*fb > 0
    b = 50; fb = f(b);
    if fa*fb > 0, iv = NaN; return; end
end
for it = 1:100
    c = 0.5*(a+b); fc = f(c);
    if abs(fc) < 1e-12, iv = c; return; end
    if fa*fc <= 0, b = c; fb = fc; else, a = c; fa = fc; end
end
iv = 0.5*(a+b);
end
