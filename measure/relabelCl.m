function [newE, no_allcl] = relabelCl(E) 

[N,M] = size(E); % no. of clustering
newE = zeros(N,M);

%--- first clustering
ucl = unique(E(:,1)); % all clusters in i-th clustering
if (max(E(:,1) ~= length(ucl)))
    for j = 1:length(ucl)
        newE(E(:,1) == ucl(j),1) = j; % re-labelling
    end
end

%--- the rest of the clustering
for i = 2:M
    ucl = unique(E(:,i)); % all clusters in i-th clustering
    prevCl = length(unique(newE(:,[1:i-1])));
    for j = 1:length(ucl)
        newE(E(:,i) == ucl(j),i) = prevCl + j; % re-labelling
    end
end

no_allcl = max(max(newE));