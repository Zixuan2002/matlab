function [U,T,V,w,info] = mvpfcm3(X, c, opts)

H = numel(X);
n = size(X{1},1);

alpha   = opts.alpha;
beta    = opts.beta;
a       = opts.a;
b       = opts.b;
q       = opts.q;
eta     = opts.eta;
maxIter = opts.maxIter;
tol     = opts.tol;

opts.wNoise = 0.4;    % 初始噪声强度（0.02–0.1 都合理）
opts.wDecay = 30;      % 退火速度（越小衰减越快）

if isscalar(eta), eta = eta * ones(1,c); end
eta = eta(:)';

kmeansRep = 5;
if isfield(opts,'kmeansRep'), kmeansRep = opts.kmeansRep; end

epsD = 1e-12;

% ---- init V (per view), U hard from view1, T=U, w uniform (row-sum=1) ----
% 在 mvpfcm3 函数内部，找到 K-means 那一段，直接注释掉或替换为：

% ==== 修改开始：纯随机初始化 ====
% 不使用 kmeans，直接随机生成 U
U = rand(n, c);
U = U ./ sum(U, 2); % 归一化，保证行和为1
T = U; 

% 根据随机的 U 计算初始 V (中心)
V = cell(H,1);
for h = 1:H
    % 简单的加权计算初始中心
    Um = U .^ alpha; 
    V{h} = (Um' * X{h}) ./ (sum(Um,1)' + 1e-10);
end

% 初始化 View 权重
w = ones(c,H) / H;
% ==== 修改结束 ====
info.obj = zeros(maxIter,1);

for it = 1:maxIter
    % ---- dist2 ----
    dist2 = cell(H,1);
    for h = 1:H
        dist2{h} = sqdist(X{h}, V{h});   % n x c
    end

    % ---- 直接用 sum_h w_{j,h}^q * dist2 来做后续更新（不单独"定义Dij"）----
    G = epsD * ones(n,c);
    for h = 1:H
        G = G + dist2{h} .* ((w(:,h)').^q);   % n x c
    end

    % ---- Update U (Eq.35) ----
    tmp  = G.^(-1/(alpha-1));
    Unew = tmp ./ sum(tmp,2);

    % ---- Update T (Eq.38) ----
    ratio = (b * G) ./ (ones(n,1) * eta);
    Tnew  = 1 ./ (1 + ratio.^(1/(beta-1)));

    % ---- Update V (Eq.31) ----
    Coeff = a*(Unew.^alpha) + b*(Tnew.^beta); % n x c
    for h = 1:H
        V{h} = (Coeff' * X{h}) ./ (sum(Coeff,1)' + epsD);  % c x d_h
        dist2{h} = sqdist(X{h}, V{h});                     % 更新后用于 w/obj
    end

    % ---- Update w_{j,h} (Eq.42) ----
    S = zeros(c,H);
    for h = 1:H
        S(:,h) = sum(Coeff .* dist2{h}, 1)';    % c x 1
    end
    S = max(S, epsD);

    wnew = S.^(-1/(q-1));
    wnew = wnew ./ (sum(wnew,2) + epsD);        % row-sum=1
    
    % ---- stochastic relaxation on w ----
    if isfield(opts,'wNoise') && opts.wNoise > 0
        % 退火：前期噪声大，后期自动减小
        tau = opts.wNoise * exp(-it / opts.wDecay);

        noise = tau * randn(size(wnew));
        wnew  = wnew .* exp(noise);        % log-normal 扰动，保持正数
        wnew  = wnew ./ (sum(wnew,2) + epsD);
    end


    % ---- Objective (Eq.29) ----
    J1 = sum(sum((wnew.^q) .* S));
    J2 = sum( eta .* sum((1 - Tnew).^beta, 1) );
    info.obj(it) = J1 + J2;

    % ---- stop ----
    if it > 1
        if abs(info.obj(it)-info.obj(it-1)) / max(1,abs(info.obj(it-1))) < tol
            info.obj = info.obj(1:it);
            info.iter = it;
            U = Unew; T = Tnew; w = wnew;
            return;
        end
    end

    U = Unew; T = Tnew; w = wnew;
end

info.iter = maxIter;
end

function D = sqdist(A, B)
AA = sum(A.^2, 2);
BB = sum(B.^2, 2)';
D  = AA + BB - 2*(A*B');
D  = max(D, 0);
end