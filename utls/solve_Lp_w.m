function   x   =  solve_Lp_w( y, lambda, p )
% lambda here presents the weights vector
J     =   4;  %2
% tau is generalized thresholding vector

if isscalar(lambda)
    lambda_vec = lambda * ones(size(y));
else
    lambda_vec = lambda;
end

tau   = (2*lambda_vec.*(1-p)).^(1/(2-p)) ...
      + p*lambda_vec.*(2*(1-p)*lambda_vec).^((p-1)/(2-p));
x     =   zeros( size(y) );
% i0 is the number of zeros after thresholding
i0    =   find( abs(y)>tau );


if ~isempty(i0)
    y0      = y(i0);
    t       = abs(y0);
    lambda0 = lambda_vec(i0);
    for j = 1:J
        t = abs(y0) - p * lambda0 .* (t).^(p-1);
    end
    x(i0) = sign(y0) .* t;
end