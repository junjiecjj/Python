function k_distribute = K_distribute(total_num, p,f3db,clasify)%
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******K分布程序         　　　　　　　　
%%%%%%%　幅度为相干K分布******%
j = sqrt(-1);
sigmaf=f3db/2.354;
rand('state',sum(100*clock));       
d1 = rand(1,total_num);               % 随机序列                
rand('state',7*sum(100*clock)+3);
d2 = rand(1,total_num);
xi = 2*sqrt(-2*log(d1)).*cos(2*pi*d2); % 正交且独立得高斯序列
xq = 2*sqrt(-2*log(d1)).*sin(2*pi*d2);
clear d1;
clear d2;
%%%%------------求滤波器系数，用傅里叶级数展开法-----------------------------
f=linspace(-500,500,total_num);          %频率采样  0~1000是频率范围
% 
switch clasify(6)
    case 1
        H=exp(-(f).^2/(2*sigmaf^2));     %高斯谱滤波器的幅频响应
    case 2
        H=(1./(1+((f)/f3db).^2));     %kexi谱滤波器的幅频响应
    case 3
        H=1./(1+abs((f./f3db).^3));     %立方谱滤波器的幅频响应
end
r=sqrt(real(H));       %%%%% 所需要产生的随机序列的相关性            
XI=fft(xi);
XQ=fft(xq);
HI=XI.*r; 
HQ=XQ.*r;
xxi=ifft(HI);
xxq=ifft(HQ);   
vmuc =p; % 形状参数0..1~10之间变化，越小越非对称
xisigmac = std(xxi);
ximuc = mean(xxi);
xxi = (xxi-ximuc)/xisigmac;
xqsigmac = std(xxq);
xqmuc = mean(xxq);
xxq = (xxq-xqmuc)/xqsigmac;       % 化为标准的正态分布（归一化的高斯谱）
xx_data = xxi+j*xxq;                % 所要得到的符合要求的杂波数据
clear xxi;
clear xxq;
tmpdat = randn(1,total_num);
[b,a] = butter(5,0.01);
sk_dat = filter(b,a,tmpdat);
clear tmpdat;
sk_dat = sk_dat/std(sk_dat);
%%%%---------------下面的程序解非线性方程------
max_z = 6;
step = 0.005;
table_z = 0:step:max_z;% 建一张非线性变换表
table_s = nonlinear_eq_sirp(table_z,vmuc);
for n = 1:total_num
    index = floor(abs(sk_dat(n))/max_z*length(table_z)+1);
    sk_dat(n) = table_s(index);
end
k_distribute = xx_data.*sk_dat;    % K分布杂波数据