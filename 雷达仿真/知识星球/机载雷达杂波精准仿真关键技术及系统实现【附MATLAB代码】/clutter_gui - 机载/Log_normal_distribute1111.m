function log_normal_distribute = Log_normal_distribute(total_num,p,q,f3db,clasify)%
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******对数分布分布程序                                         ****************%
%%%%%%%　幅度对数分布分布  频谱为高斯分布     ****************%
%*******Created by huo en lai,1st                 ****************%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% prf = 1000;                        % 脉冲重复频率
% lambda = 0.05;                     % 波长
% sigmav = 1.0;                      %杂波的速度标准差
% re_num = 16;                       %脉冲数
% dis_num = 200;                     %距离门数
% azi_num = 200;                     %方位上的点数
%%
global clasify;
j = sqrt(-1);

% total_num = re_num * azi_num * dis_num;                       % 雷达回波(总的样点数)，一帧表示一个重复周期
sigmaf=f3db/2.354;         % 多普勒频率
rand('state',sum(100*clock));
d1 = rand(1,total_num);
rand('state',7*sum(100*clock)+3);
d2 = rand(1,total_num);
xi = 2*sqrt(-2*log(d1)).*cos(2*pi*d2);     % 正交且独立得高斯序列
clear d1;
clear d2;
%%%%------------求滤波器系数，用频率采样法-----------------------------
N=300;                        %对功率谱频域采样点数目
f=linspace(0,1000,N);          %频率采样  0~1000是频率范围
% % 
switch clasify(6)
    case 1
        H=exp(-(f).^2/(2*sigmaf^2));     %高斯谱滤波器的幅频响应
    case 2
        H=sqrt(1./(1+((f)/f3db).^2));     %kexi谱滤波器的幅频响应
    case 3
        H=sqrt(1./(1+((f)/f3db).^3));     %立方谱滤波器的幅频响应
end
coeff=ifft(H);
coe_num=12;
% for n = 1:2*coe_num+1
%      if n <= coe_num+1
%          b(n) = 1/2*coeff(coe_num+2-n);
%      else
%          b(n) = 1/2*coeff(n-coe_num);
%      end
% end
 for n=1:2*coe_num+1;          %一般序列可用共轭对称序列和共轭反对称序列之和表示。这里求的是                 
     if n<=coe_num+1;          %coeff 序列的共轭对称部分b(n),FT[b(n)]=Re(FT[coeff(n)]);具体可参考
         b(n)=1/2*coeff(coe_num+2-n);%丁玉美《数字信号处理》（第二版）P32.
     elseif n==coe_num+2;            
         b(n)=coeff(n-coe_num);      %求出b(n)后将其向右平移[（2*coe_num+1）-1]/2
     else                            %使其物理可实现并具有线性相位。
         b(n)=1/2*coeff(n-coe_num);  
     end                             
 end
%%%%------------------------生成高斯谱杂波----------------------------------
xxi = conv(b,xi);                          % 序列与滤波器系数卷积   
clear xi;
xxi = xxi(coe_num*2+1 : total_num+coe_num*2);     % 目的是去掉暂态点 个数是滤波器的阶数，通过卷积理解
xisigmac = std(xxi);
ximuc = mean(xxi);
xxi = (xxi-ximuc)/xisigmac;       % 化为标准的正态分布（归一化的高斯谱）
muc = q;                         % 中位值
% sigmac = 0.6;                     % 形状参数
sigmac = p;
xxi = sigmac*xxi+log(muc);        
log_normal_distribute = exp(xxi);                 % 对数正态分布的杂波序列