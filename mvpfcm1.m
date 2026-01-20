function [U,T,V,w,info] = mvpfcm1(X, c, opts)
% MVPFCM1_OPTIMIZED: 针对运行速度进行了数学层面的优化
% 核心改动：预计算数据平方和，避免在迭代中重复运算

    % --- 1. 参数读取 ---
    H = numel(X);
    n = size(X{1},1);
    
    alpha   = opts.alpha;
    beta    = opts.beta;
    a       = opts.a;
    b       = opts.b;
    q       = opts.q;
    maxIter = opts.maxIter;
    tol     = opts.tol;
    
    % 处理 eta (默认为1)
    if isfield(opts, 'eta')
        eta = opts.eta;
    else
        eta = ones(1,c); 
    end
    if isscalar(eta), eta = eta * ones(1,c); end
    
    % 处理 kmeans 初始化次数 (外部控制以提速)
    if isfield(opts,'kmeansRep')
        kmeansRep = opts.kmeansRep;
    else
        kmeansRep = 1; % 默认只跑一次，追求速度
    end
    
    epsD = 1e-12;

    % --- 2. 核心加速：预计算数据的平方范数 ---
    % 解释：||x - v||^2 = x^2 + v^2 - 2xv
    % x^2 在迭代过程中永远不变，没必要每次都算
    X_sq = cell(H,1);
    for h = 1:H
        X_sq{h} = sum(X{h}.^2, 2); % n x 1
    end

    % --- 3. 初始化 (Initialization) ---
   V = cell(H,1);

if isfield(opts,'initV') && isfield(opts,'initIdx')
    V = opts.initV;
    idx0 = opts.initIdx;
else
    [idx0, V{1}] = kmeans(X{1}, c, 'Replicates', kmeansRep, 'MaxIter', 100, 'Display','off');
    for h = 2:H
        [~, V{h}] = kmeans(X{h}, c, 'Replicates', kmeansRep, 'MaxIter', 100, 'Display','off');
    end
end

U = zeros(n,c);
U(sub2ind([n,c], (1:n)', idx0)) = 1;
T = U;

    w = ones(1,H) / H;  % 满足约束 sum(w)=1
    
    info.obj = zeros(maxIter,1);

    % --- 4. 主循环 (Main Loop) ---
    for it = 1:maxIter
        
        % --- Step A: 计算距离矩阵 (极速版) ---
        dist2 = cell(H,1);
        G = epsD * ones(n,c);
        
        for h = 1:H
            % 快速欧氏距离计算：D = X_sq + V_sq - 2*X*V'
            V_sq = sum(V{h}.^2, 2)';         % 1 x c (中心点在变，所以要算)
            D = bsxfun(@plus, X_sq{h}, V_sq) - 2 * (X{h} * V{h}');
            D = max(D, 0);                   % 修正数值误差导致的负数
            dist2{h} = D;
            
            % 累加 G (用于更新 U 和 T)
            G = G + (w(h)^q) * D;
        end
        
        % --- Step B: Update U (Eq derived from constraints) ---
        % Formula: U_ij = (G_ij)^(-1/(alpha-1)) / sum(...)
        tmp  = G.^(-1/(alpha-1));
        Unew = bsxfun(@rdivide, tmp, sum(tmp,2) + epsD);
        
        % --- Step C: Update T (Typicality) ---
        % Formula: T_ij = 1 / (1 + (b*G_ij / eta_j)^(1/(beta-1)))
        ratio = (b * G) ./ (repmat(eta, n, 1));
        Tnew  = 1 ./ (1 + ratio.^(1/(beta-1)));
        
        % --- Step D: Update V (Cluster Centers) ---
        % Formula: V_j = sum((aU^alpha + bT^beta)*x) / sum(...)
        Coeff = a*(Unew.^alpha) + b*(Tnew.^beta);     % n x c
        sumCoeff = sum(Coeff, 1)' + epsD;              % c x 1 (分母)
        
        for h = 1:H
            % 矩阵乘法代替循环求和，速度快
            V{h} = (Coeff' * X{h}) ./ sumCoeff;
        end
        
        % --- Step E: Update w (View Weights) ---
        % Formula: w_h = S_h^(-1/(q-1)) / sum(...)
        S_vec = zeros(1,H);
        for h = 1:H
            S_vec(h) = sum(sum(Coeff .* dist2{h}));
        end
        S_vec = max(S_vec, epsD);
        
        wnew = S_vec.^(-1/(q-1));
        wnew = wnew ./ (sum(wnew) + epsD);            
        
        % --- Step F: Objective Function (用于判断收敛) ---
        % Eq (1): Term1 + Term2
        J1 = sum((wnew.^q) .* S_vec);
        J2 = sum( eta .* sum((1 - Tnew).^beta, 1) ); % 假设 eta 是行向量
        info.obj(it) = J1 + J2;
        
        % --- 收敛判定 ---
        if it > 1
            diff = abs(info.obj(it)-info.obj(it-1));
            if diff / max(1, abs(info.obj(it-1))) < tol
                info.obj  = info.obj(1:it);
                info.iter = it;
                U = Unew; T = Tnew; w = wnew;
                return;
            end
        end
        
        % 更新迭代变量
        U = Unew; T = Tnew; w = wnew;
    end
    
    info.iter = maxIter;
end