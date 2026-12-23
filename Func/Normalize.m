function X = Normalize(X,opt)
% Copyright (c) 2026 Zhoumin Lu
% SPDX-License-Identifier: MIT

if opt.norm == 1
    X = (X-mean(X,1)) ./ max(std(X,0,1),eps);
elseif opt.norm == 2
    X = X ./ max(sqrt(sum(X.^2,2)),eps);
end

end
