function log_normal_distribute = Log_normal_distribute(total_num,p,q, f3db,clasify)%
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******对数分布分布程序                                         ****************%
%%%%%%%　幅度对数分布分布  *********
%*******Created by huo en lai,1st ****************%                   % 雷达回波(总的样点数)，一帧表示一个重复周期
sigmaf=f3db/2.354;         
rand('state',sum(100*clock));
d1 = rand(1,total_num);
rand('state',7*sum(100*clock)+3);
d2 = rand(1,total_num);
xi = 2*sqrt(-2*log(d1)).*cos(2*pi*d2);     % 正交且独立得高斯序列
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
HI=XI.*r; 
xxi=ifft(HI);
clear xi;
xisigmac = std(xxi);
ximuc = mean(xxi);
xxi = (xxi-ximuc)/xisigmac;       % 化为标准的正态分布（归一化的高斯谱）
muc = q;                         % 中位值
sigmac=p;
xxi = sigmac*xxi+log(muc);        
log_normal_distribute = exp(xxi);                 % 对数正态分布的杂波序列