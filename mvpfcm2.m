function [U,T,V,w,info] = mvpfcm2(X, c, opts)

H = numel(X);
n = size(X{1},1);

alpha = opts.alpha;
beta  = opts.beta;
a     = opts.a;
b     = opts.b;
eta   = opts.eta(:)';
maxIter = opts.maxIter;
tol = opts.tol;

epsD = 1e-12;

%% ===== init =====
if isfield(opts,'initV')
    V = opts.initV;
else
    V = cell(H,1);
    for h=1:H
        [~,V{h}] = kmeans(X{h},c,'Replicates',1,'MaxIter',100,'Display','off');
    end
end

% init U from view-1
D0 = sqdist(X{1},V{1});
[~,idx]=min(D0,[],2);
U = full(sparse(1:n,idx,1,n,c));
T = U;
w = ones(1,H);

info.obj=zeros(maxIter,1);

%% ===== main loop =====
for it=1:maxIter

    D = zeros(n,c);
    dist2 = cell(H,1);

    for h=1:H
        dist2{h} = sqdist(X{h},V{h});
        D = D + w(h)*dist2{h};
    end
    D = max(D,epsD);

    % U
    tmp = D.^(-1/(alpha-1));
    U = tmp ./ sum(tmp,2);

    % T
    ratio = (b*D) ./ (ones(n,1)*eta);
    T = 1 ./ (1 + ratio.^(1/(beta-1)));

    % V (vectorized)
    Wgt = a*(U.^alpha) + b*(T.^beta);
    for h=1:H
        Xh = X{h};
        for j=1:c
            wj = Wgt(:,j);
            V{h}(j,:) = (wj'*Xh) / max(sum(wj),epsD);
        end
    end

    % w
    S=zeros(1,H);
    for h=1:H
        S(h)=max(sum(sum(Wgt.*dist2{h})),epsD);
    end
    gm=exp(mean(log(S)));
    w=gm./S;

    % obj
    J1=0;
    for h=1:H
        J1=J1+w(h)*sum(sum(Wgt.*dist2{h}));
    end
    J2=sum(eta.*sum((1-T).^beta,1));
    info.obj(it)=J1+J2;

    if it>1 && abs(info.obj(it)-info.obj(it-1))/max(1,info.obj(it-1))<tol
        info.obj=info.obj(1:it);
        info.iter=it;
        return;
    end
end

info.iter=maxIter;
end

function D = sqdist(A, B)
AA = sum(A.^2, 2);
BB = sum(B.^2, 2)';
D  = AA + BB - 2*(A*B');
D  = max(D, 0);
end