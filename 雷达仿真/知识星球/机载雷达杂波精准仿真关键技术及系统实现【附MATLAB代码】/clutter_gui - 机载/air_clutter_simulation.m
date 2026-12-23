function varargout = air_clutter_simulation(varargin)
gui_Singleton = 1;
gui_State = struct('gui_Name',       mfilename, ...
                   'gui_Singleton',  gui_Singleton, ...
                   'gui_OpeningFcn', @air_clutter_simulation_OpeningFcn, ...
                   'gui_OutputFcn',  @air_clutter_simulation_OutputFcn, ...
                   'gui_LayoutFcn',  [] , ...
                   'gui_Callback',   []);
if nargin && ischar(varargin{1})
    gui_State.gui_Callback = str2func(varargin{1});
end

if nargout
    [varargout{1:nargout}] = gui_mainfcn(gui_State, varargin{:});
else
    gui_mainfcn(gui_State, varargin{:});
end
% End initialization code - DO NOT EDIT
% --- Executes just before air_clutter_simulation is made visible.
function air_clutter_simulation_OpeningFcn(hObject, eventdata, handles, varargin)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% cmd='wmic diskdrive get SerialNumber';
% [~,result]=system(cmd);
% fields=textscan(result,'%s','Delimiter','/n');
% fields=strtrim(fields{1});
% serialNO=fields{2};%%得到序列号
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% serialNO=des(serialNO);%%加密
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% value_e=exist('C:\Program Files\clutter_simulation\license.dat','file');
% if(value_e==0)
% code=inputdlg('请输入序列号完成注册');
% code=cell2mat(code);
% if(isequal(code,serialNO)==0)
%     errordlg('您输入的序列号无效，谢谢！','提示');
%     pause(2);
%     exit;
% end
%   folder_clutter='C:/Program Files/clutter_simulation';
%   mkdir(folder_clutter);
%   %save('C:\Program Files\clutter_simulation\license.dat','serialNO');
%   fid=fopen('C:\Program Files\clutter_simulation\license.dat','wt');
%   fprintf(fid,'%s',serialNO);
%   fclose(fid);
%  else
%      fid=fopen('C:\Program Files\clutter_simulation\license.dat','r');
%      s=fscanf(fid,'%s');
%      fclose(fid);
%      if(strcmp(serialNO,s)==0)
%         errordlg('序列号验证失败，谢谢！','提示');
%         pause(2);
%         exit;
%      end
% end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        %%默认值初始化



        global automatic_ground_flag;
                global orbit_flag;
        orbit_flag=0;
        automatic_ground_flag=0;


 
        set(handles.radiobutton1,'value',1);
        
        set(handles.radiobutton3,'value',1);
        set(handles.radiobutton4,'value',0);
       
        
        set(handles.popupmenu1,'value',1);
        set(handles.popupmenu2,'value',1);
      
        set(handles.popupmenu4,'value',1);
        set(handles.popupmenu5,'value',1);
       
        
        set(handles.edit1,'string',4);
        set(handles.edit2,'string',4.01);
        set(handles.edit3,'string',0);
        set(handles.edit4,'string',50000);
        set(handles.edit5,'string',0);
        set(handles.edit6,'string',0.00126);
        set(handles.edit7,'string',1.5707);
        set(handles.edit8,'string',0.14);
        set(handles.edit9,'string',1);
        set(handles.edit10,'string',15);
        set(handles.edit11,'string',1);

        set(handles.edit13,'string',0);
        set(handles.edit14,'string',5);
        set(handles.edit15,'string',10);
        set(handles.edit16,'string',10);
        set(handles.edit17,'string',100);
        set(handles.edit18,'string',200);
        set(handles.edit19,'string',5);
        set(handles.edit20,'string',1);
        set(handles.edit21,'string',1.2);
        set(handles.edit22,'string',2);
        set(handles.edit23,'string',50);
        set(handles.edit24,'string',5);
        set(handles.edit25,'string',5);
       
        
        set(handles.edit28,'string',40000);
        set(handles.edit29,'string',60000);
        set(handles.edit1,'enable','off');
        set(handles.edit2,'enable','off');
        set(handles.edit3,'enable','on');
        set(handles.edit4,'enable','on');
        set(handles.edit5,'enable','on');
        set(handles.edit6,'enable','off');
        set(handles.edit7,'enable','off');
        set(handles.edit8,'enable','off');
        set(handles.edit9,'enable','off');
        set(handles.edit10,'enable','on');
        set(handles.edit11,'enable','on');

        set(handles.edit13,'enable','on');
        set(handles.edit14,'enable','on');
        set(handles.edit15,'enable','on');
        set(handles.edit16,'enable','on');
        set(handles.edit17,'enable','on');
        set(handles.edit18,'enable','on');
        set(handles.edit19,'enable','on');
        set(handles.edit20,'enable','on');
        set(handles.edit21,'enable','on');
        set(handles.edit22,'enable','off');
        set(handles.edit23,'enable','on');
        set(handles.edit24,'enable','on');
        set(handles.edit25,'enable','on');
        
       
        set(handles.edit28,'enable','on');
        set(handles.edit29,'enable','on');
        set(handles.popupmenu1,'enable','on');
        set(handles.popupmenu2,'enable','off');
      
        set(handles.popupmenu4,'enable','on');
        set(handles.popupmenu5,'enable','on');
       
        
 
        set(handles.pushbutton2,'enable','on');      
        
     
        set(handles.pushbutton5,'enable','on');
        set(handles.pushbutton6,'enable','on');
        set(handles.pushbutton7,'enable','off');
        set(handles.pushbutton8,'enable','off');
        set(handles.pushbutton9,'enable','off');
        
        set(handles.checkbox1,'value',0);
  
% Choose default command line output for air_clutter_simulation
handles.output = hObject;

% Update handles structure
guidata(hObject, handles);

% UIWAIT makes air_clutter_simulation wait for user response (see UIRESUME)
% uiwait(handles.figure1);


% --- Outputs from this function are returned to the command line.
function varargout = air_clutter_simulation_OutputFcn(hObject, eventdata, handles) 
varargout{1} = handles.output;



function edit1_Callback(hObject, eventdata, handles)
% --- Executes during object creation, after setting all properties.
function edit1_CreateFcn(hObject, eventdata, handles)
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end
function edit2_Callback(hObject, eventdata, handles)
% hObject    handle to edit2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit2 as text
%        str2double(get(hObject,'String')) returns contents of edit2 as a double


% --- Executes during object creation, after setting all properties.
function edit2_CreateFcn(hObject, eventdata, handles)

if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end
function edit3_Callback(hObject, eventdata, handles)
% hObject    handle to edit3 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit3 as text
%        str2double(get(hObject,'String')) returns contents of edit3 as a double


% --- Executes during object creation, after setting all properties.
function edit3_CreateFcn(hObject, eventdata, handles)

if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end
function edit4_Callback(hObject, eventdata, handles)
% hObject    handle to edit4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit4 as text
%        str2double(get(hObject,'String')) returns contents of edit4 as a double


% --- Executes during object creation, after setting all properties.
function edit4_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end
function checkbox1_Callback(hObject, eventdata, handles)
% hObject    handle to checkbox1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
%%地形自定义
global automatic_ground_flag;
if(get(handles.checkbox1,'value'))
    set(handles.radiobutton3,'value',1);
    set(handles.radiobutton4,'value',0);
   
    set(handles.popupmenu1,'enable','off');
    set(handles.popupmenu2,'enable','off');
    
    set(handles.edit6,'enable','on');
    set(handles.edit7,'enable','on');
    set(handles.edit8,'enable','on');
    set(handles.edit9,'enable','on');
    automatic_ground_flag=1;
else
    set(handles.popupmenu1,'enable','on');
    set(handles.edit6,'enable','off');
    set(handles.edit7,'enable','off');
    set(handles.edit8,'enable','off');
    set(handles.edit9,'enable','off');
    automatic_ground_flag=0;
end
% --- Executes on button press in checkbox1.


% Hint: get(hObject,'Value') returns toggle state of checkbox1
% --- Executes on button press in pushbutton3.

function edit5_Callback(hObject, eventdata, handles)
% hObject    handle to edit5 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit5 as text
%        str2double(get(hObject,'String')) returns contents of edit5 as a double


% --- Executes during object creation, after setting all properties.
function edit5_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit5 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit6_Callback(hObject, eventdata, handles)
% hObject    handle to edit6 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit6 as text
%        str2double(get(hObject,'String')) returns contents of edit6 as a double


% --- Executes during object creation, after setting all properties.
function edit6_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit6 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit7_Callback(hObject, eventdata, handles)
% hObject    handle to edit7 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit7 as text
%        str2double(get(hObject,'String')) returns contents of edit7 as a double


% --- Executes during object creation, after setting all properties.
function edit7_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit7 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit8_Callback(hObject, eventdata, handles)
% hObject    handle to edit8 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit8 as text
%        str2double(get(hObject,'String')) returns contents of edit8 as a double


% --- Executes during object creation, after setting all properties.
function edit8_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit8 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit9_Callback(hObject, eventdata, handles)
% hObject    handle to edit9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit9 as text
%        str2double(get(hObject,'String')) returns contents of edit9 as a double


% --- Executes during object creation, after setting all properties.
function edit9_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit10_Callback(hObject, eventdata, handles)
% hObject    handle to edit10 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit10 as text
%        str2double(get(hObject,'String')) returns contents of edit10 as a double


% --- Executes during object creation, after setting all properties.
function edit10_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit10 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit11_Callback(hObject, eventdata, handles)
% hObject    handle to edit11 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit11 as text
%        str2double(get(hObject,'String')) returns contents of edit11 as a double


% --- Executes during object creation, after setting all properties.
function edit11_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit11 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end





function edit13_Callback(hObject, eventdata, handles)
% hObject    handle to edit23 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit23 as text
%        str2double(get(hObject,'String')) returns contents of edit23 as a double


% --- Executes during object creation, after setting all properties.
function edit13_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit23 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on button press in radiobutton1.
function radiobutton1_Callback(hObject, eventdata, handles)
% hObject    handle to radiobutton1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hint: get(hObject,'Value') returns toggle state of radiobutton1
      
        set(handles.radiobutton3,'enable','on');
        set(handles.radiobutton4,'enable','on');
        
           
        set(handles.popupmenu1,'enable','on');
        set(handles.popupmenu2,'enable','off');
       
        set(handles.popupmenu4,'enable','on');
        set(handles.popupmenu5,'enable','on');
        set(handles.edit11,'enable','on');

        set(handles.edit21,'enable','on');
        set(handles.edit22,'enable','off');
        set(handles.edit23,'enable','on');
    
     
        set(handles.edit28,'enable','on');
        set(handles.edit29,'enable','on');


function edit14_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit14_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit15_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject2,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit15_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit16_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit16_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit17_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit17_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on button press in pushbutton1.

% --- Executes on button press in radiobutton3.
function radiobutton3_Callback(hObject, eventdata, handles)
% hObject    handle to radiobutton3 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hint: get(hObject,'Value') returns toggle state of radiobutton3
        set(handles.radiobutton4,'value',0);
        
        set(handles.popupmenu1,'enable','on'); 
        set(handles.popupmenu2,'enable','off');
        
  
        set(handles.edit13,'enable','on');        
        set(handles.edit14,'enable','on');
% --- Executes on button press in radiobutton4.
function radiobutton4_Callback(hObject, eventdata, handles)
% hObject    handle to radiobutton4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

        set(handles.radiobutton3,'value',0);
        
        set(handles.popupmenu1,'enable','off');
        set(handles.popupmenu2,'enable','on'); 
   
        set(handles.edit13,'enable','on');        
        set(handles.edit14,'enable','on');



% --- Executes on selection change in popupmenu1.
function popupmenu1_Callback(hObject, eventdata, handles)
% hObject    handle to popupmenu1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: contents = cellstr(get(hObject,'String')) returns popupmenu1 contents as cell array
%        contents{get(hObject,'Value')} returns selected item from popupmenu1


% --- Executes during object creation, after setting all properties.
function popupmenu1_CreateFcn(hObject, eventdata, handles)
% hObject    handle to popupmenu1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: popupmenu controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on selection change in popupmenu2.
function popupmenu2_Callback(hObject, eventdata, handles)
% hObject    handle to popupmenu2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: contents = cellstr(get(hObject,'String')) returns popupmenu2 contents as cell array
%        contents{get(hObject,'Value')} returns selected item from popupmenu2


% --- Executes during object creation, after setting all properties.
function popupmenu2_CreateFcn(hObject, eventdata, handles)
% hObject    handle to popupmenu2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: popupmenu controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on selection change in popupmenu2.
function popupmenu3_Callback(hObject, eventdata, handles)
% hObject    handle to popupmenu2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: contents = cellstr(get(hObject,'String')) returns popupmenu2 contents as cell array
%        contents{get(hObject,'Value')} returns selected item from popupmenu2


% --- Executes during object creation, after setting all properties.
function popupmenu3_CreateFcn(hObject, eventdata, handles)
% hObject    handle to popupmenu2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: popupmenu controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on selection change in popupmenu4.
function popupmenu4_Callback(hObject, eventdata, handles)
% hObject    handle to popupmenu4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
flag_fenbu=get(handles.popupmenu4,'value');
if(flag_fenbu==1)
   set(handles.edit21,'enable','on');
   set(handles.edit22,'enable','off');
elseif(flag_fenbu==2||flag_fenbu==3)
   set(handles.edit21,'enable','on');
   set(handles.edit22,'enable','on');
   elseif(flag_fenbu==4)
   set(handles.edit21,'enable','off');
   set(handles.edit22,'enable','on');
end
   
    
% Hints: contents = cellstr(get(hObject,'String')) returns popupmenu4 contents as cell array
%        contents{get(hObject,'Value')} returns selected item from popupmenu4


% --- Executes during object creation, after setting all properties.
function popupmenu4_CreateFcn(hObject, eventdata, handles)
% hObject    handle to popupmenu4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: popupmenu controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on selection change in popupmenu5.
function popupmenu5_Callback(hObject, eventdata, handles)
% hObject    handle to popupmenu5 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: contents = cellstr(get(hObject,'String')) returns popupmenu5 contents as cell array
%        contents{get(hObject,'Value')} returns selected item from popupmenu5


% --- Executes during object creation, after setting all properties.
function popupmenu5_CreateFcn(hObject, eventdata, handles)
% hObject    handle to popupmenu5 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: popupmenu controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit18_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit18_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit19_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit19_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit20_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit20_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit21_Callback(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit20 as text
%        str2double(get(hObject,'String')) returns contents of edit20 as a double


% --- Executes during object creation, after setting all properties.
function edit21_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit20 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on selection change in popupmenu6.



% --- Executes on button press in pushbutton3.
function pushbutton2_Callback(hObject, eventdata, handles)
global radar_time;
global radar_x;
global radar_y;
global radar_z;
global orbit_flag;
      
%%导入轨迹
[filename, pathname] = uigetfile('*.xlsx', '请选择波形数据文件','MultiSelect', 'on');
 if isequal(filename,0)
     errordlg('取消文件导入?','文件错误');
    else
        wave_path = fullfile(pathname, filename);
        obitdate= xlsread(wave_path);
        radar_time=obitdate(:,1);
        radar_x=obitdate(:,2);
        radar_y=obitdate(:,3);
        radar_z=obitdate(:,4);
        set(handles.edit1,'enable','on');
        set(handles.edit2,'enable','on');
        orbit_flag=1;
 end

%%
function edit22_Callback(hObject, eventdata, handles)

function edit22_CreateFcn(hObject, eventdata, handles)

if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit23_Callback(hObject, eventdata, handles)

function edit23_CreateFcn(hObject, eventdata, handles)

if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on button press in pushbutton9.

function pushbutton5_Callback(hObject, eventdata, handles)
%%   %保存设置  功能为实现？   2016-06-07
msgbox('参数设置完成','提示');
set(handles.pushbutton7,'enable','on');
%%
function pushbutton6_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
%%  恢复默认
        %%默认值初始化



        global automatic_ground_flag;
        global orbit_flag;
        orbit_flag=0;
        automatic_ground_flag=0;
 


        set(handles.radiobutton1,'value',1);
       
        set(handles.radiobutton3,'value',1);
        set(handles.radiobutton4,'value',0);
      
        
        set(handles.popupmenu1,'value',1);
        set(handles.popupmenu2,'value',1);
        
        set(handles.popupmenu4,'value',1);
        set(handles.popupmenu5,'value',1);
        
        
        set(handles.edit1,'string',4);
        set(handles.edit2,'string',4.01);
        set(handles.edit3,'string',0);
        set(handles.edit4,'string',50000);
        set(handles.edit5,'string',0);
        set(handles.edit6,'string',0.00126);
        set(handles.edit7,'string',1.5707);
        set(handles.edit8,'string',0.14);
        set(handles.edit9,'string',1);
        set(handles.edit10,'string',15);
        set(handles.edit11,'string',1);

        set(handles.edit13,'string',0);
        set(handles.edit14,'string',5);
        set(handles.edit15,'string',10);
        set(handles.edit16,'string',10);
        set(handles.edit17,'string',100);
        set(handles.edit18,'string',200);
        set(handles.edit19,'string',5);
        set(handles.edit20,'string',1);
        set(handles.edit21,'string',1.2);
        set(handles.edit22,'string',2);
        set(handles.edit23,'string',50);
        set(handles.edit24,'string',5);
        set(handles.edit25,'string',5);
        
        
        set(handles.edit28,'string',40000);
        set(handles.edit29,'string',60000);
        set(handles.edit1,'enable','off');
        set(handles.edit2,'enable','off');
        set(handles.edit3,'enable','on');
        set(handles.edit4,'enable','on');
        set(handles.edit5,'enable','on');
        set(handles.edit6,'enable','off');
        set(handles.edit7,'enable','off');
        set(handles.edit8,'enable','off');
        set(handles.edit9,'enable','off');
        set(handles.edit10,'enable','on');
        set(handles.edit11,'enable','on');

        set(handles.edit13,'enable','on');
        set(handles.edit14,'enable','off');
        set(handles.edit15,'enable','on');
        set(handles.edit16,'enable','on');
        set(handles.edit17,'enable','on');
        set(handles.edit18,'enable','on');
        set(handles.edit19,'enable','on');
        set(handles.edit20,'enable','off');
        set(handles.edit21,'enable','on');
        set(handles.edit22,'enable','off');
        set(handles.edit23,'enable','on');
        set(handles.edit24,'enable','on');
        set(handles.edit25,'enable','on');
        
     
        set(handles.edit28,'enable','on');
        set(handles.edit29,'enable','on');
        set(handles.popupmenu1,'enable','on');
        set(handles.popupmenu2,'enable','off');
       
        set(handles.popupmenu4,'enable','on');
        set(handles.popupmenu5,'enable','on');
      
        
       
        set(handles.pushbutton2,'enable','on');      
      
     
        set(handles.pushbutton5,'enable','on');
        set(handles.pushbutton6,'enable','on');
        set(handles.pushbutton7,'enable','off');
        set(handles.pushbutton8,'enable','off');
        set(handles.pushbutton9,'enable','off');
        
        set(handles.checkbox1,'value',0);
       
        
        
%%
% --- Executes on button press in pushbutton9.
function pushbutton7_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
%%杂波数据生成   生成杂波 按钮
global orbit_flag;

global Rmin;
global Rmax;
global radar_time;   %  每个雷达坐标对应的时刻
global radar_x;
global radar_y;
global radar_z;
global clasify;%各种分类。包括1,波形（线性调频，非线性调频，相位编码，步进频，导入），2杂波类型，3 自定（，或沙漠丘陵山谷农田） 4海情，5幅度谱 瑞利等，6功率谱 高斯等。
%global simulation_method_flag;%模拟方法标志位0代表分布模型，1代表基准图模型
global dis_step;
global azi_step;

global c_velocity;

global f3db;

%global beamform_flag;%方向图导入与否标志位0代表使用内置的sinc方向图，1代表外部导入
global theta_0;
global phi_0;
global frequence0;
global prf;
global fs;
global BandWidth;
global pulse_width;

global A;
global B;
global C;
global D;

global clutter_x;
global clutter_y;
global clutter_z;

global start_time;
global end_time;

global p;
global q;
if(orbit_flag==0)
        errordlg('请您事先导入载机轨迹','文件错误');
else
clutter_x=str2double(get(handles.edit3,'string'));
clutter_y=str2double(get(handles.edit4,'string'));
clutter_z=str2double(get(handles.edit5,'string'));

start_time=str2double(get(handles.edit1,'string'));
end_time=str2double(get(handles.edit2,'string'));

A=str2double(get(handles.edit6,'string'));
B=str2double(get(handles.edit7,'string'));
C=str2double(get(handles.edit8,'string'));
D=str2double(get(handles.edit9,'string'));

p=str2double(get(handles.edit21,'string'));
q=str2double(get(handles.edit22,'string'));

global clutterdate;

    clasify(1)=1;   %线性调频,非线性调频等

if(get(handles.radiobutton3,'value'))   %地面 海面 气象
clasify(2)=1;
end
if(get(handles.radiobutton4,'value'))
 clasify(2)=2;
end


if(get(handles.checkbox1,'value'))  %自定
    clasify(3)=5;
else
clasify(3)=get(handles.popupmenu1,'value');
end
clasify(4)=get(handles.popupmenu2,'value');
%clasify(5)=1;
clasify(5)=get(handles.popupmenu4,'value');
clasify(6)=get(handles.popupmenu5,'value');
%%
dis_step=str2double(get(handles.edit10,'string'));  %距离，方向，俯仰 分辨率
azi_step=str2double(get(handles.edit11,'string'));

c_velocity=str2double(get(handles.edit13,'string'));  %杂波中心速度
radar_Lr=str2double(get(handles.edit14,'string'));  %损耗率
f3db=str2double(get(handles.edit23,'string'));

Rmin=str2double(get(handles.edit28,'string'));
Rmax=str2double(get(handles.edit29,'string'));

  theta_0=str2double(get(handles.edit24,'string'));%方位第一零点宽
  phi_0=str2double(get(handles.edit25,'string'));%俯仰第一零点宽

frequence0=str2double(get(handles.edit15,'string'));  %中心频率
prf=str2double(get(handles.edit16,'string'));   %脉冲重频
fs=str2double(get(handles.edit18,'string'));    %采样频率
BandWidth=str2double(get(handles.edit17,'string'));  %带宽
pulse_width=str2double(get(handles.edit19,'string'));  %脉宽占空比
Radar_P=str2double(get(handles.edit20,'string'));   %发射功率
Radar_P=Radar_P*1e3;
frequence0 = frequence0 * 1e9;
BandWidth = BandWidth * 1e6;
prf = prf * 1e3;
%%

% 
% # ITEM2
% 
pulse_width = pulse_width *1e-2;%占空比
fs = fs * 1e6;
theta_0=theta_0.*pi./180;
phi_0=phi_0.*pi./180;
azi_step = azi_step .*pi ./180;   %单位为弧度

h= waitbar(0,'请等待...');
clutterdate=clutter_generate(Rmin,Rmax,radar_time,radar_x,radar_y,radar_z,A,B,C,D,p,q,clutter_x,clutter_y,clutter_z,start_time,end_time,c_velocity,dis_step,azi_step,theta_0,phi_0,frequence0,prf,fs,BandWidth,pulse_width,clasify,f3db,radar_Lr,Radar_P);
set(handles.pushbutton8,'enable','on');
set(handles.pushbutton9,'enable','on');
close(h);
end
% --- Executes on button press in pushbutton9.
function pushbutton8_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with hanfssffsdles and user data (see GUIDATA)
%%
check_gui;
% --- Executes on button press in pushbutton9.
% function pushbutton9_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
%%
function pushbutton9_Callback(hObject, eventdata, handles)

%%保存杂波数据

global Rmin;
global Rmax;
global clasify;%各种分类。包括波形，杂波类型，分布类型等。
%global simulation_method_flag;%模拟方法标志位0代表分布模型，1代表基准图模型
global dis_step;
global azi_step;
global ele_step;
global c_velocity;

global f3db;
global automatic_ground_flag;

global theta_0;
global phi_0;

global frequence0;
global prf;
global fs;
global BandWidth;
global pulse_width;


global A;
global B;
global C;
global D;

global clutter_x;
global clutter_y;
global clutter_z;

global start_time;
global end_time;

global p;
global q;
global clutterdate;%杂波时域数据
datasave(automatic_ground_flag,A,B,C,D,p,q,clutter_x,clutter_y,clutter_z,start_time,end_time,Rmin,Rmax,clasify,dis_step,azi_step,ele_step,c_velocity,f3db,theta_0,phi_0,frequence0,prf,BandWidth,fs,pulse_width,clutterdate);

function edit24_Callback(hObject, eventdata, handles)
% hObject    handle to edit24 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit24 as text
%        str2double(get(hObject,'String')) returns contents of edit24 as a double


% --- Executes during object creation, after setting all properties.
function edit24_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit24 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on button press in checkbox2.
% hObject    handle to checkbox2 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hint: get(hObject,'Value') returns toggle state of checkbox2
% --- Executes on button press in pushbutton9.

function edit25_Callback(hObject, eventdata, handles)
% hObject    handle to edit25 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit25 as text
%        str2double(get(hObject,'String')) returns contents of edit25 as a double


% --- Executes during object creation, after setting all properties.
function edit25_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit25 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end
% --- Executes when figure1 is resized.
function edit31_CreateFcn(hObject, eventdata, handles)

function figure1_ResizeFcn(hObject, eventdata, handles)
% hObject    handle to figure1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --- Executes when user attempts to close figure1.
% hObject    handle to figure1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hint: delete(hObject) closes the figure
delete(hObject);


% --- Executes on button press in checkbox1.
% hObject    handle to checkbox1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hint: get(hObject,'Value') returns toggle state of checkbox1


% --- Executes on button press in pushbutton4.
% hObject    handle to pushbutton4 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)



function edit26_Callback(hObject, eventdata, handles)
% hObject    handle to edit26 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit26 as text
%        str2double(get(hObject,'String')) returns contents of edit26 as a double


% --- Executes during object creation, after setting all properties.
function edit26_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit26 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit27_Callback(hObject, eventdata, handles)
% hObject    handle to edit27 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit27 as text
%        str2double(get(hObject,'String')) returns contents of edit27 as a double


% --- Executes during object creation, after setting all properties.
function edit27_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit27 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit28_Callback(hObject, eventdata, handles)


% hObject    handle to edit28 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit28 as text
%        str2double(get(hObject,'String')) returns contents of edit28 as a double


% --- Executes during object creation, after setting all properties.
function edit28_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit28 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end



function edit29_Callback(hObject, eventdata, handles)
% hObject    handle to edit29 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Hints: get(hObject,'String') returns contents of edit29 as text
%        str2double(get(hObject,'String')) returns contents of edit29 as a double


% --- Executes during object creation, after setting all properties.
function edit29_CreateFcn(hObject, eventdata, handles)
% hObject    handle to edit29 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    empty - handles not created until after all CreateFcns called

% Hint: edit controls usually have a white background on Windows.
%       See ISPC and COMPUTER.
if ispc && isequal(get(hObject,'BackgroundColor'), get(0,'defaultUicontrolBackgroundColor'))
    set(hObject,'BackgroundColor','white');
end


% --- Executes on button press in pushbutton10.
function pushbutton10_Callback(hObject, eventdata, handles)
% hObject    handle to pushbutton10 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% global Rmin;
% global Rmax;
% global radar_time;
% global radar_x;
% global radar_y;
% global radar_z;
% global clasify;%各种分类。包括波形，杂波类型，分布类型等。
% global simulation_method_flag;%模拟方法标志位0代表分布模型，1代表基准图模型
% global dis_step;
% global azi_step;
% global ele_step;
% global c_velocity;
% global f3db;

% global beamform_flag;%方向图导入与否标志位0代表使用内置的sinc方向图，1代表外部导入
% global theta_0;
% global phi_0;
% global frequence0;
% global prf;
% global fs;
% global BandWidth;
% global pulse_width;

% global A;
% global B;
% global C;
% global D;
% global clutter_x;
% global clutter_y;
% global clutter_z;
% global start_time;
% global end_time;
% global p;
% global q;
% global clutterdata;
% global distribute_array;
% global clutterdate;
% global sst;
% global theta0;
% global phi0;
% global beam_form_g;
% global re_num;   
% global dem_array_sigma; %%%距离*方位


clear  Rmin;
clear  Rmax;
clear  radar_time;
clear  radar_x;
clear  radar_y;
clear  radar_z;
clear  clasify;%各种分类。包括波形，杂波类型，分布类型等。

clear  dis_step;
clear  azi_step;
clear  ele_step;
clear  c_velocity;
clear  f3db;


clear  theta_0;
clear  phi_0;
clear  frequence0;
clear  prf;
clear  fs;
clear  BandWidth;
clear  pulse_width;

clear  A;
clear  B;
clear  C;
clear  D;
clear  clutter_x;
clear  clutter_y;
clear  clutter_z;
clear  start_time;
clear  end_time;
clear  p;
clear  q;
clear  clutterdata;
clear  distribute_array;
clear  clutterdate;
clear  sst;
clear  theta0;
clear  phi0;
clear  beam_form_g;
clear  re_num;   



% --- Executes on button press in pushbutton9.

% hObject    handle to pushbutton9 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)


% --------------------------------------------------------------------
function Untitled_1_Callback(hObject, eventdata, handles)
% hObject    handle to Untitled_1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
aboutARCSTER;
