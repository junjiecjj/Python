function rayleigh_distribute = Rayleigh_distribute(total_num,p,f3db,clasify)
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******瑞利分布程序                                         ****************%
%%%%%%%　幅度为瑞利分布 
%%
sigmac=p;
j = sqrt(-1); 
sigmaf=f3db/2.354;
randn('state',sum(100*clock));
d1 = rand(1,total_num);
randn('state',7*sum(100*clock)+3);
d2 = rand(1,total_num);
xi = 2*sqrt(-2*log(d1)).*cos(2*pi*d2);     % 正交且独立得高斯序列
xq = 2*sqrt(-2*log(d1)).*sin(2*pi*d2);
clear d1;
clear d2;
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
xisigmac = std(xxi);%标准差
ximuc = mean(xxi);
xxi = (xxi-ximuc)/xisigmac;
xqsigmac = std(xxq);
xqmuc = mean(xxq);
xxq = (xxq-xqmuc)/xqsigmac;
xxi = sigmac*xxi;                 %使瑞利分布杂波具有指定的标准差
xxq = sigmac*xxq;
rayleigh_distribute = xxi+j*xxq;