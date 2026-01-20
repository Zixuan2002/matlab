%% main_mvpfcm2_best_only_with_qreport.m
clear; clc; close all;

% %% 1) Load data 
% T = readtable('testing.csv');
% 
% y = strtrim(string(T{:,1}));
% [~,~,y] = unique(categorical(y));
% c = numel(unique(y));
% 
% Xall = double(table2array(T(:,2:end)));  % n x 27
% X = cell(2,1);
% X{1} = zscore(Xall(:,1:9));
% X{2} = zscore(Xall(:,10:27));
% H = numel(X);

% %% 1) Load ISdata from txt
% T = readtable('IS.txt', 'ReadVariableNames', false);
% y = T{:, end}; 
% [~, ~, y] = unique(y);
% c = numel(unique(y));
% Xall = table2array(T(:, 1:end-1)); 
% Xall = double(Xall); 
% X = cell(2, 1);
% X{1} = zscore(Xall(:, 1:9)); 
% X{2} = zscore(Xall(:, 10:18)); 
% H = numel(X);       % 视图数量
% n = size(X{1}, 1);  % 样本数量

% %% 1) Load data  (X: cell views, y: labels, c: #classes, H: #views)
% data = load('data.mat');  % 改成你的实际路径/文件名
% 
% Xraw = data.X;                 % 1×H cell
% y    = double(data.Y(:));      % n×1
% 
% % 保险：确保标签是 1..c 的连续整数
% [~,~,y] = unique(y);
% 
% H = numel(Xraw);
% n = numel(y);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});      % 原始可能是 d×n
% 
%     % 统一成 n×d（样本在行）
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';             % d×n -> n×d
%     end
% 
%     if size(Xh,1) ~= n
%         error('View %d has %d samples, but y has %d samples.', h, size(Xh,1), n);
%     end
% 
%     X{h} = Xh;
% end
% 
% c = numel(unique(y));          % 这里应为 20

%%COIL20，MSRC-v1
S = load('MSRC-v1.mat');     % contains: X (1x4 cell), Y (210x1)

Xraw  = S.X;                 % 1×4 cell
ytrue = double(S.Y(:));      % 210×1
[~,~,ytrue] = unique(ytrue); % ensure labels are 1..c
c = numel(unique(ytrue));

H = numel(Xraw);
n = numel(ytrue);

X = cell(H,1);
for h = 1:H
    Xh = double(Xraw{h});    % could be n×d or d×n

    % enforce n×d (samples in rows)
    if size(Xh,1) ~= n && size(Xh,2) == n
        Xh = Xh.';           % d×n -> n×d
    end
    if size(Xh,1) ~= n
        error('View %d has %d samples, but Y has %d.', h, size(Xh,1), n);
    end

    X{h} = zscore(Xh);       % recommended for distance-based clustering
end
y = ytrue;

% %% Load data (MNIST-10k.mat)
% S = load('MNIST-10k.mat');     
% Xraw  = S.X;                  
% y= double(S.Y(:));        
% [~,~,y] = unique(y);  
% c = numel(unique(y));
% H = numel(Xraw);
% n = numel(y);
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});      
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';             
%     end
%     if size(Xh,1) ~= n
%         error('View %d has %d samples, but Y has %d.', h, size(Xh,1), n);
%     end
%     X{h} = zscore(Xh);       
% end

% %%Caltech_2
% S = load('Caltech_2.mat');
% D = S.Caltech_2;
% 
% Xraw = D.data;
% y = double(D.Y(:));
% [~,~,ytrue] = unique(y);
% c = numel(unique(y));
% 
% H = numel(Xraw);
% n = numel(y);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});
%     if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
%     if size(Xh,1) ~= n, error('View %d size mismatch.', h); end
%     X{h} = zscore(Xh);
% end

% %%txt：IS,foresttype，IA，SD1,SD2
% A = readmatrix('SD2.txt', 'Delimiter', {'\t',' '});
% 
% X = cell(1,1);
% X{1} = zscore(A(:,1:end-1));   % n×d
% y = A(:,end);
% [~,~,y] = unique(y);
% c = numel(unique(y));
% 
% H = numel(X);
% n = size(X{1},1);


%% 2) fixed opts
opts.eta       = ones(1,c);
opts.kmeansRep = 1;          % 不再重复
opts.verbose   = false;

%% 3) parameter ranges
ab_list    = 0.5:0.5:5.0;
alpha_list = 1.1:0.1:2.0;
beta_list  = 1.1:0.1:2.0;

%% 4) fast kmeans init (ONCE)
V0 = cell(H,1);
for h = 1:H
    rng(1234+h);
    [~,V0{h}] = kmeans(X{h}, c, 'Replicates',1,'MaxIter',100,'Display','off');
end
opts.initV = V0;

%% 5) Stage-1 coarse (FAST)
opts.maxIter = 80;
opts.tol     = 1e-4;
R1 = 1;
topK = 10;

ab_coarse    = 0.5:1.0:5.0;
alpha_coarse = 1.1:0.2:2.0;
beta_coarse  = 1.1:0.2:2.0;

rows = [];

for a = ab_coarse
for b = ab_coarse
if abs(a-b)>2, continue; end
for al = alpha_coarse
for be = beta_coarse

    opts.a=a; opts.b=b; opts.alpha=al; opts.beta=be;

    rng(1000+round(10*a)+round(10*b)+round(10*al)+round(10*be));
    [U,T,~,~,~] = mvpfcm2(X,c,opts);

    score = a*(U.^al) + b*(T.^be);
    [~,pred] = max(score,[],2);
    acc = bestPermACC(y,pred,c);

    rows(end+1,:) = [a b al be acc]; %#ok<SAGROW>

end
end
end
end

rows = sortrows(rows,-5);
rows = rows(1:min(topK,size(rows,1)),:);

%% 6) Stage-2 refined (VERY SMALL)
opts.maxIter = 120;
opts.tol     = 1e-5;
R2 = 3;

best.acc = -inf;

for k = 1:size(rows,1)
    a0=rows(k,1); b0=rows(k,2);
    al0=rows(k,3); be0=rows(k,4);

    al_cand = intersect(alpha_list,[al0-0.1 al0 al0+0.1]);
    be_cand = intersect(beta_list, [be0-0.1 be0 be0+0.1]);

    for al = al_cand
    for be = be_cand
        opts.a=a0; opts.b=b0; opts.alpha=al; opts.beta=be;

        accs=zeros(R2,1);
        for r=1:R2
            rng(2000+k*100+r);
            [U,T,~,~,~] = mvpfcm2(X,c,opts);
            score = a0*(U.^al) + b0*(T.^be);
            [~,pred]=max(score,[],2);
            accs(r)=bestPermACC(y,pred,c);
        end

        if mean(accs)>best.acc
            best.acc=mean(accs);
            best.a=a0; best.b=b0;
            best.alpha=al; best.beta=be;
        end
    end
    end
end

%% 7) Final rerun (STRICT)
opts.a=best.a; opts.b=best.b;
opts.alpha=best.alpha; opts.beta=best.beta;
opts.maxIter=200; opts.tol=1e-6;
K=30;
accs=zeros(K,1); nmis=zeros(K,1);
preds = zeros(numel(y), K);   % <- 保存每次的pred
wmat=zeros(K,H);

for k=1:K
    rng(9000+k);
    [U,T,~,w,~] = mvpfcm2(X,c,opts);

    score = opts.a*(U.^opts.alpha) + opts.b*(T.^opts.beta);
    [~,pred]=max(score,[],2);

    preds(:,k) = pred;                 % <- 保存
    accs(k)=bestPermACC(y,pred,c);
    nmis(k)=NMI(y,pred);
    wmat(k,:)=w(:)';
end
% 选"ACC最接近median"的那一次作为代表
[~,midIdx] = min(abs(accs - median(accs)));
ri_med = RI(y, preds(:,midIdx));



fprintf('\n=== MVPFCM2 FAST BEST ===\n');
fprintf('a=%.1f b=%.1f alpha=%.1f beta=%.1f\n',best.a,best.b,best.alpha,best.beta);
fprintf('ACC = %.4f ± %.4f\n',mean(accs),std(accs));
fprintf('NMI = %.4f ± %.4f\n',mean(nmis),std(nmis));
fprintf('RI  = %.4f (computed on median-ACC run #%d)\n', ri_med, midIdx);



%% ===== helper: best permutation ACC (c small) =====
function acc = bestPermACC(gt, pred, c)
gt = gt(:); pred = pred(:);

% confusion matrix: rows=gt class, cols=pred class
C = zeros(c,c);
for i = 1:numel(gt)
    gi = gt(i); pi = pred(i);
    if gi>=1 && gi<=c && pi>=1 && pi<=c
        C(gi, pi) = C(gi, pi) + 1;
    end
end

% maximize trace(C(:,perm))  <=> minimize cost = max(C)-C
cost = max(C(:)) - C;

if exist('matchpairs','file') == 2
    pairs = matchpairs(cost, 1e9);   % pairs: [row col]
    best = 0;
    for k = 1:size(pairs,1)
        best = best + C(pairs(k,1), pairs(k,2));
    end
    acc = best / numel(gt);
else
    % fallback to Hungarian (below)
    assign = hungarian(cost);
    best = sum(C(sub2ind([c,c], (1:c)', assign(:))));
    acc = best / numel(gt);
end
end


function val = NMI(gt, pred)
gt = gt(:); pred = pred(:);
n = numel(gt);
ug = unique(gt); up = unique(pred);
Cg = numel(ug); Cp = numel(up);

N = zeros(Cg, Cp);
for i = 1:Cg
    for j = 1:Cp
        N(i,j) = sum(gt==ug(i) & pred==up(j));
    end
end

Pi = sum(N,2) / n;
Pj = sum(N,1) / n;
Pij = N / n;

MI = 0;
for i = 1:Cg
    for j = 1:Cp
        if Pij(i,j) > 0
            MI = MI + Pij(i,j) * log(Pij(i,j) / (Pi(i)*Pj(j) + eps));
        end
    end
end
Hg = -sum(Pi .* log(Pi + eps));
Hp = -sum(Pj .* log(Pj + eps));
val = MI / sqrt(Hg*Hp + eps);
end

function val = RI(gt, pred)
gt = gt(:); pred = pred(:);
n = numel(gt);
agree = 0;
total = n*(n-1)/2;

for i = 1:n-1
    for j = i+1:n
        same_gt   = (gt(i)==gt(j));
        same_pred = (pred(i)==pred(j));
        if same_gt == same_pred
            agree = agree + 1;
        end
    end
end
val = agree / total;
end
