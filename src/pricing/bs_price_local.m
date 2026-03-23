function price = bs_price_local(S0,K,r,q,T,sigma)
if sigma <= 0
    price = max(S0*exp(-q*T) - K*exp(-r*T), 0);
    return;
end
vol = sigma * sqrt(max(T,1e-20));
d1 = (log(S0./K) + (r - q + 0.5*vol.^2)) ./ vol;
d2 = d1 - vol;
Nd1 = 0.5*(1+erf(d1/sqrt(2)));
Nd2 = 0.5*(1+erf(d2/sqrt(2)));
price = S0*exp(-q*T) .* Nd1 - K*exp(-r*T) .* Nd2;
end
