function [y,objV] = shrinkObj(a,rho,norm,sX,varargin)


if ~exist('varargin','var')
   opts = [];
else
    opts = varargin;
end

a=reshape(a,sX);
norm = lower(norm);

switch norm
    
    case 'tsvd_1'
        % a=reshape(x + 1/rho*uhat, [n1,n2,n3])
         [y,objV] =proxF_tSVD_1(a,rho,opts);

    otherwise
        error('Invalid Norm')

end

y = y(:);

end
 