function price = black76_price_local(F, K, T, sigma)
if sigma <= 0
    price = max(F-K,0);
    return;
end
vol = sigma * sqrt(max(T,1e-20));
d1 = (log(F./K) + 0.5*vol.^2) ./ vol;
d2 = d1 - vol;
Nd1 = 0.5*(1+erf(d1/sqrt(2)));
Nd2 = 0.5*(1+erf(d2/sqrt(2)));
price = F .* Nd1 - K .* Nd2;
end
