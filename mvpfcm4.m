function [U,T,V,W,info] = mvpfcm4(X, c, opts)
H = numel(X);
n = size(X{1},1);

alpha   = opts.alpha;
beta    = opts.beta;
a       = opts.a;
b       = opts.b;
maxIter = opts.maxIter;
tol     = opts.tol;


if ~isfield(opts,'eta'), error('opts.eta is required (scalar or 1xc).'); end
eta = opts.eta;
if isscalar(eta), eta = repmat(eta,1,c); end
eta = eta(:)';  % 1xc


% init 
% init 
V = cell(H,1);
if isfield(opts,'initV')
    V = opts.initV;
    % build idx by nearest centers in view-1
    d1 = sqdist(X{1}, V{1});
    [~, idx] = min(d1, [], 2);
else
    V = cell(H,1);
    [idx, V{1}] = kmeans(X{1}, c, 'Start','plus', 'Replicates',1, 'MaxIter',200, 'Display','off');
    for h = 2:H
        [~, V{h}] = kmeans(X{h}, c, 'Start','plus', 'Replicates',1, 'MaxIter',200, 'Display','off');
    end
end
U = full(sparse(1:n, idx, 1, n, c));
U = U ./ (sum(U,2) + eps);
T = U;
W = ones(c,H);


Jhist = zeros(maxIter,1);

for it = 1:maxIter
    % Update V 
    A = a*(U.^alpha) + b*(T.^beta);                 
    for h = 1:H
        V{h} = centers_update(X{h}, A);             
    end
    d = cell(H,1);
    for h = 1:H
        d{h} = sqdist(X{h}, V{h});                 
    end

    D = zeros(n,c);
    for h = 1:H
        D = D + d{h} .* (W(:,h)');                 
    end
    D = D + eps;

    %  Update U 
    Unew = D.^(-1/(alpha-1));
    Unew = Unew ./ (sum(Unew,2) + eps);

    % Update T 
    Tnew = zeros(n,c);
    pT = 1/(beta-1);
    for j = 1:c
        Tnew(:,j) = 1 ./ (1 + ((b*D(:,j))./(eta(j)+eps)).^pT);
    end
    Tnew = min(max(Tnew,0),1);

    % Update W (
    Anew = a*(Unew.^alpha) + b*(Tnew.^beta);
    Q = zeros(c,H);
    for h = 1:H
        Q(:,h) = sum(Anew .* d{h}, 1)';             
    end
    Q = Q + eps;
    g = exp(mean(log(Q),2));                        % c x 1
    Wnew = g ./ Q;                                  % c x H

    % objective 
    J = sum(sum(Wnew .* Q));
    for j = 1:c
        J = J + eta(j) * sum((1 - Tnew(:,j)).^beta);
    end
    Jhist(it) = J;

    U = Unew; T = Tnew; W = Wnew;

    if it > 1 && abs(Jhist(it)-Jhist(it-1)) / (abs(Jhist(it-1))+eps) < tol
        Jhist = Jhist(1:it);
        break;
    end
end

info.J = Jhist;
info.eta = eta;

end

% helpers 
function Vh = centers_update(Xh, A)
c = size(A,2);
Vh = (A' * Xh) ./ (sum(A,1)' + eps);                % c x d
end
function D = sqdist(Xh, Vh)
% Xh: n x d, Vh: c x d
XX = sum(Xh.^2, 2);          % n x 1
VV = sum(Vh.^2, 2)';         % 1 x c
D  = XX + VV - 2*(Xh*Vh');   % n x c
D  = max(D, eps);
end

