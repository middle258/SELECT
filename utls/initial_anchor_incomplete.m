function [P, A, Z, loss] = initial_anchor_incomplete(X, anchor,id)
%
%  min |WX-AZ|^2  s.t. WW'=I, A'A=I, Z>=0, Z'1 = 1.
%

n = size(X,2);
m = anchor;
gamma = 0.1;

rng(3);
[U, ~, V] = svd(rand(anchor, size(X,1)), 'econ');
P = U*V';
clear U V


A = zeros(anchor, m);
Z = zeros(m, n);
MAX_Iter =  20;
loss = 0;
X_mask = X.*id;
for iter = 1:MAX_Iter
    Z_mask = Z.*id;
    err = norm(P*X_mask-A*Z_mask, "fro")^2;
    loss(iter) = err + gamma*norm(Z,"fro")^2;

    % update Z
    tZ = A'*P*X_mask;
    for ii = 1:n
        Z(:,ii) = EProjSimplex_new(tZ(:,ii));
    end

    % update A
    tempA = P*X_mask*Z_mask';
    
    [U, ~, V] = svd(tempA, 'econ');
    A = U*V';
    clear U V
    
    % update P
    [U, ~, V] = svd(A*Z_mask*X_mask', 'econ');
    P = U*V';
    clear U V
    
    eps = 1e-2;
    if (iter>3) && ( abs((loss(iter-1)-loss(iter))/(loss(iter-1)))<eps)
        break
    end
end
%plot(loss)
end



