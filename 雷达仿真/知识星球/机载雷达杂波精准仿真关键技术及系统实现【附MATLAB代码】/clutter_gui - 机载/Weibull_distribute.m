function weibull_distribute = Weibull_distribute(total_num,p,q,f3db,clasify)%
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******韦伯尔分布程序         　　　　　　　　　　
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%
%%%%--------幅度为相干韦布尔分布  --------
j = sqrt(-1);
sigmaf=f3db/2.354;     % 多普勒频率
rand('state',sum(100*clock));       % 产生服从~~U（0，1）的随机序列
d1 = rand(1,total_num);               % 随机序列                
rand('state',7*sum(100*clock)+3);
d2 = rand(1,total_num);
xi = 2*sqrt(-2*log(d1)).*cos(2*pi*d2); % 正交且独立的高斯序列  N（0，1）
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
xisigmac = std(xxi);
ximuc = mean(xxi);
xxi = (xxi-ximuc)/xisigmac;
xqsigmac = std(xxq);
xqmuc = mean(xxq);
xxq = (xxq-xqmuc)/xqsigmac;       % 化为标准的正态分布（归一化的高斯谱）
% p = 1.5;                          % 形状参数1<=p<=2;当 p = 1.时为对数分布，尖峰分布，当p=2时，为瑞利分布；
% q=2.2;
sigmac_w = sqrt((q.^p)/2);          % 线性滤波后的方差
xxi = sigmac_w .*xxi;                 
xxq = sigmac_w .*xxq;
ydati = ((xxi.^2+xxq.^2).^(1/p-0.5)).*xxi;
ydatq = ((xxi.^2+xxq.^2).^(1/p-0.5)).*xxq;     
clear xxi;
clear xxq;
weibull_distribute = ydati+j*ydatq;            % 韦布尔分布杂波数据
