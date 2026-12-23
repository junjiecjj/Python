function  datasave(automatic_ground_flag,beamform_flag,A,B,C,D,p,q,clutter_x,clutter_y,clutter_z,start_time,end_time,dem_dis_step,dem_azi_step,Rmin,Rmax,clasify,dis_step,azi_step,ele_step,c_velocity,f3db,rain_ratio,theta_0,phi_0,frequence0,prf,BandWidth,fs,pulse_width,freq_step,time_y)
echo_character = zeros(1,128);


echo_character(1,3)=beamform_flag;
echo_character(1,4) =  clasify(1);%%信号形式
echo_character(1,5) =  clasify(2);%%杂波大类
echo_character(1,6) =  clasify(3);%%地杂波小类
echo_character(1,7) =  clasify(4);%%海杂波小类
echo_character(1,8) =  clasify(5);%%气象杂波小类
echo_character(1,9) =  clasify(6);%%幅度分布
echo_character(1,10) =  clasify(7);%%功率谱分布
echo_character(1,11) =  clutter_x;
echo_character(1,12) =  clutter_y;
echo_character(1,13) =  clutter_z;
echo_character(1,14) =  dis_step;%
echo_character(1,15) =  azi_step* 180 /pi;%%方位分辨率
echo_character(1,16) =  ele_step* 180 /pi;%%俯仰分辨率
echo_character(1,17) =  c_velocity;%%杂波中心径向速度
echo_character(1,18) =  start_time;
echo_character(1,19) =  end_time;
echo_character(1,20) =  p;
echo_character(1,21) =  q;
echo_character(1,22) =  A;
echo_character(1,23) =  B;
echo_character(1,24) =  C;
echo_character(1,25) =  D;
echo_character(1,26) =  rain_ratio;
echo_character(1,27) =  f3db;
echo_character(1,28) =  theta_0* 180 /pi;
echo_character(1,29) =  phi_0* 180 /pi;
echo_character(1,30) =  frequence0/(1e9);
echo_character(1,31) =  prf/(1e6);
echo_character(1,32) =  BandWidth/(1e6);
echo_character(1,33) =  fs/(1e6);
echo_character(1,34) =  pulse_width*1e2;
echo_character(1,35) =  freq_step/(1e6);
echo_character(1,36) =  Rmin;
echo_character(1,37) =  Rmax;
echo_character(1,38) =  dem_dis_step;
echo_character(1,39) =  dem_azi_step;
echo_character(1,40) = automatic_ground_flag;
if(clasify(6)==1)
    echo_character(1,20) =  p;
    echo_character(1,21) =  -10000.0;
else if(clasify(6)==4)
         echo_character(1,21) =  q;
    echo_character(1,20) =  -10000.0;  
    else
    echo_character(1,20) =  p;
    echo_character(1,21) =  q;
    end
end
if(automatic_ground_flag)
 echo_character(1,22) =  A;
 echo_character(1,23) =  B;
 echo_character(1,24) =  C;
 echo_character(1,25) =  D;
else
 echo_character(1,22) =  -10000.0;
echo_character(1,23) =  -10000.0;
echo_character(1,24) =  -10000.0;
echo_character(1,25) =  -10000.0;
end



if(beamform_flag)
    echo_character(1,28) =  -10000.0;
    echo_character(1,29) =  -10000.0;
end
if(clasify(1)==4)
  echo_character(1,35) =  freq_step/(1e6);
else
  echo_character(1,35)=-10000.0; 
end

if(clasify(2)==3)
   echo_character(1,26) =  rain_ratio;%%降雨
   echo_character(1,16) =  ele_step* 180 /pi;%%俯仰分辨率
   echo_character(1,6)=-10000.0;
   echo_character(1,7)=-10000.0; 
else
   echo_character(1,26) =  -10000.0;%%降雨
   echo_character(1,16) =  -10000.0;%%俯仰分辨率
end
if(clasify(2)==1)
    echo_character(1,7)=-10000.0;
    echo_character(1,8)=-10000.0;
end
if(clasify(2)==2)
    echo_character(1,6)=-10000.0;
    echo_character(1,8)=-10000.0;
end
head_fole=echo_character;
[filename,pathname] = uiputfile('*.dat','保存数据到...');
if isequal(filename,0)
    errordlg('取消保存','警告！');
else
    h_waitbar = waitbar(0,'请等待...');
    str_clutter_callback = fullfile(pathname, filename);
    fid = fopen(str_clutter_callback, 'wb');
    fwrite(fid,head_fole,'double');
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    head_frame_sign = 13;
    body_frame_sign = 15;
    tail_frame_sign = 14;
    head_frame = zeros(1,10);
    time_y_dim2 = (size(time_y,2));
    time_y_dim1 = (size(time_y,1));
    % max(max(time_y))
    time_y = time_y ./ (max(max(abs(time_y)))) .* 2048;

    %%%%为了满足一帧的数据长度为512bit的整数倍%%%%%%%%
    length_time_y = 20*fix((time_y_dim2+10)/20); %%%%改：帧头文件相当于10个复数杂波数据
    if length_time_y < time_y_dim2+10   %%%%改为使包括帧头文件在内能被512bit整除
        time_y = [time_y,zeros(time_y_dim1,length_time_y+20-time_y_dim2-10)];
    end

    real_time_y = int16(real(time_y));
    imag_time_y = int16(imag(time_y));
%
    for n = 1 : time_y_dim1
        head_frame(1) = n-1;
        fwrite(fid,head_frame(1:5),'bit24');
        fwrite(fid,head_frame_sign,'bit8');
        fwrite(fid,head_frame(6:10),'bit24');
        fwrite(fid,head_frame_sign,'bit8');
        for m = 1 : size(real_time_y,2)/5-2
           data_temp = [real_time_y(n,5*(m-1)+1:5*(m)); imag_time_y(n,5*(m-1)+1:5*(m))];
            data_temp = reshape(data_temp,1,10);
            fwrite(fid,data_temp,'bit12');
            fwrite(fid,body_frame_sign,'bit8');

        end
        for m = size(real_time_y,2)/5-1 : size(real_time_y,2)/5

            data_temp = [real_time_y(n,5*(m-1)+1:5*(m)); imag_time_y(n,5*(m-1)+1:5*(m))];
            data_temp = reshape(data_temp,1,10);
            fwrite(fid,data_temp,'bit12');
            fwrite(fid,tail_frame_sign,'bit8');
        end
        waitbar(n/time_y_dim1);
    end 
    fclose(fid);
    close(h_waitbar);
    msgbox('已保存','提示');
end