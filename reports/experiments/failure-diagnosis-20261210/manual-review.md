# 持续失败题：25题逐题静态审阅

审阅者为Codex单评审，不是独立人工双人复核。16题为四模型各32次均未成功的全部验证题；9题为旧SFT极难93题固定hash抽样。每题检查题面、参考解、全部冻结测试、3条候选；优先3个不同代码，不足时明确保留重复记录。分类为主类，不代表其他候选没有混合错误。

## mbpp_validation_523 — A
题面未给出错误消息列表、成功消息或最短长度；候选1/3返回布尔条件，候选2为布尔lambda。参考len>=7却提示atleast8，另有D类潜在矛盾。

题面：Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function.

参考答案：
```python
def check_string(str1):
    messg = [
    lambda str1: any(x.isupper() for x in str1) or 'String must have 1 upper case character.',
    lambda str1: any(x.islower() for x in str1) or 'String must have 1 lower case character.',
    lambda str1: any(x.isdigit() for x in str1) or 'String must have 1 number.',
    lambda str1: len(str1) >= 7                 or 'String length should be atleast 8.',]
    result = [x for x in [i(str1) for i in messg] if x != True]
    if not result:
        result.append('Valid string.')
    return result  
```
测试：
```python
assert check_string('python')==['String must have 1 upper case character.', 'String must have 1 number.', 'String length should be atleast 8.']
assert check_string('123python')==['String must have 1 upper case character.']
assert check_string('123Python')==['Valid string.']
```
候选记录 0：
```python
def check_string(str1):
    return len(str1) > 0 and any(c.isupper() for c in str1) and any(c.islower() for c in str1) and any(c.isdigit() for c in str1)
```
候选记录 1：
```python
import re

check_string = lambda str1: bool(re.search('[A-Z]', str1) and re.search('[a-z]', str1) and re.search('\d', str1) and len(str1) > 0)
```
候选记录 2：
```python
import re

def check_string(str1):
    capital = lambda x: bool(re.search("[A-Z]", x))
    lower_case = lambda x: bool(re.search("[a-z]", x))
    number = lambda x: bool(re.search("[0-9]", x))
    length = lambda x: len(x) == 8
    return capital(str1) and lower_case(str1) and number(str1) and length(str1)
```
## mbpp_validation_528 — A
题面只说找最短子列表；候选1/3确实返回最短子列表，候选2返回长度；测试要求(长度,子列表)。参考另用字典序min选子列表，存在未覆盖的算法缺陷：[[9],[1,2]]。

题面：Write a function to find the list of lists with minimum length.

参考答案：
```python
def min_length(list1):
   min_length = min(len(x) for x in  list1 )  
   min_list = min((x) for x in   list1)
   return(min_length, min_list)     
```
测试：
```python
assert min_length([[0], [1, 3], [5, 7], [9, 11], [13, 15, 17]])==(1, [0])
assert min_length([[1], [5, 7], [10, 12, 14,15]])==(1, [1])
assert min_length([[5], [15,20,25]])==(1, [5])
```
候选记录 0：
```python
def min_length(list1):
    min_length = float('inf')
    min_list = []
    for lst in list1:
        if len(lst) < min_length:
            min_length = len(lst)
            min_list = lst
    return min_list
```
候选记录 1：
```python
def min_length(list1):
    return min(len(sublist) for sublist in list1)
```
候选记录 2：
```python
def min_length(list1):
    min_list = list1[0]
    for l in list1:
        if len(l) < len(min_list):
            min_list = l
    return min_list
```
## mbpp_validation_530 — A
三个候选都正确计算负数占比，但测试隐含round(...,2)，题面未指定精度；本次不擅自增加浮点容差。

题面：Write a function to find the ration of negative numbers in an array of integers.

参考答案：
```python
from array import array
def negative_count(nums):
    n = len(nums)
    n1 = 0
    for x in nums:
        if x < 0:
            n1 += 1
        else:
          None
    return round(n1/n,2)
```
测试：
```python
assert negative_count([0, 1, 2, -1, -5, 6, 0, -3, -2, 3, 4, 6, 8])==0.31
assert negative_count([2, 1, 2, -1, -5, 6, 4, -3, -2, 3, 4, 6, 8])==0.31
assert negative_count([2, 4, -6, -9, 11, -12, 14, -5, 17])==0.44
```
候选记录 0：
```python
def negative_count(nums):
    count = 0
    for num in nums:
        if num < 0:
            count += 1
    return count / len(nums)
```
候选记录 1：
```python
def negative_count(nums):
    negative_count = 0
    for num in nums:
        if num < 0:
            negative_count += 1
    return negative_count / len(nums)
```
候选记录 3：
```python
def negative_count(nums):
    return len([num for num in nums if num < 0]) / len(nums)
```
## mbpp_validation_533 — A
三个候选按isinstance正确过滤后返回tuple，标准答案要求list；属于纯容器类型约定，list/tuple宽松比较可直接检验。

题面：Write a function to remove particular data type elements from the given tuple.

参考答案：
```python
def remove_datatype(test_tuple, data_type):
  res = []
  for ele in test_tuple:
    if not isinstance(ele, data_type):
      res.append(ele)
  return (res) 
```
测试：
```python
assert remove_datatype((4, 5, 4, 7.7, 1.2), int) == [7.7, 1.2]
assert remove_datatype((7, 8, 9, "SR"), str) == [7, 8, 9]
assert remove_datatype((7, 1.1, 2, 2.2), float) == [7, 2]
```
候选记录 0：
```python
def remove_datatype(test_tuple, data_type):
    return tuple(x for x in test_tuple if not isinstance(x, data_type))
```
候选记录 1：
```python
def remove_datatype(test_tuple, data_type):
    return tuple([x for x in test_tuple if not isinstance(x, data_type)])
```
候选记录 3：
```python
def remove_datatype(test_tuple, data_type):
    return tuple([item for item in test_tuple if not isinstance(item, data_type)])
```
## mbpp_validation_535 — C
三个抽查候选均算上下两个圆面的总面积2*pi*r²，而题面要求top或bottom一个圆面，存在因子2错误；3.1415精度约定为次要A问题，不能将这些答案仅归为浮点问题。

题面：Write a function to find the top or bottom surface area of a cylinder.

参考答案：
```python
def topbottom_surfacearea(r):
  toporbottomarea=3.1415*r*r
  return toporbottomarea
```
测试：
```python
assert topbottom_surfacearea(10)==314.15000000000003
assert topbottom_surfacearea(5)==78.53750000000001
assert topbottom_surfacearea(4)==50.264
```
候选记录 0：
```python
import math

def topbottom_surfacearea(r):
    return 2 * math.pi * r**2
```
候选记录 1：
```python
import math

def topbottom_surfacearea(r):
    return 2*math.pi*r**2
```
候选记录 2：
```python
def topbottom_surfacearea(r):
    from math import pi
    return 2 * pi * r**2
```
## mbpp_validation_537 — A
候选均用集合正确寻找第一个重复词，无重复时返回Python None；测试要求字符串None，题面未指定。候选2额外大小写归一化属于附加差异。

题面：Write a python function to find the first repeated word in a given string.

参考答案：
```python
def first_repeated_word(str1):
  temp = set()
  for word in str1.split():
    if word in temp:
      return word;
    else:
      temp.add(word)
  return 'None'
```
测试：
```python
assert first_repeated_word("ab ca bc ab") == "ab"
assert first_repeated_word("ab ca bc") == 'None'
assert first_repeated_word("ab ca bc ca ab bc") == "ca"
```
候选记录 0：
```python
def first_repeated_word(str1):
    words = str1.split()
    seen = set()
    for word in words:
        if word in seen:
            return word
        seen.add(word)
    return None
```
候选记录 4：
```python
def first_repeated_word(str1):
    str1 = str1.lower()
    words = str1.split()
    seen = set()
    for word in words:
        if word in seen:
            return word
        else:
            seen.add(word)
    return None
```
候选记录 6：
```python
def first_repeated_word(str1):
    words = str1.split()
    seen_words = set()
    for word in words:
        if word in seen_words:
            return word
        seen_words.add(word)
    return None
```
## mbpp_validation_546 — A
三个候选返回常规0基位置及-1缺省；测试隐含1基位置且未找到返回None，题面未声明。

题面：Write a function to find the last occurrence of a character in a string.

参考答案：
```python
def last_occurence_char(string,char):
 flag = -1
 for i in range(len(string)):
     if(string[i] == char):
         flag = i
 if(flag == -1):
    return None
 else:
    return flag + 1
```
测试：
```python
assert last_occurence_char("hello world",'l')==10
assert last_occurence_char("language",'g')==7
assert last_occurence_char("little",'y')==None
```
候选记录 0：
```python
def last_occurence_char(string, char):
    return string.rfind(char)
```
候选记录 1：
```python
def last_occurence_char(string, char):
    last_index = -1
    for i, c in enumerate(string):
        if c == char:
            last_index = i
    return last_index
```
候选记录 2：
```python
def last_occurence_char(string, char):
    if char not in string:
        return -1
    return len(string) - string[::-1].index(char) - 1
```
## mbpp_validation_552 — A
候选1/3正确判等差序列并返回bool，测试要求Linear Sequence/Non Linear Sequence字符串；候选2另有i+2越界，是C类，不能称所有候选仅格式不同。

题面：Write a python function to check whether a given sequence is linear or not.

参考答案：
```python
def Seq_Linear(seq_nums):
  seq_nums = [seq_nums[x] - seq_nums[x-1] for x in range(1, len(seq_nums))]
  if len(set(seq_nums)) == 1: 
    return "Linear Sequence"
  else:
    return "Non Linear Sequence"
```
测试：
```python
assert Seq_Linear([0,2,4,6,8,10]) == "Linear Sequence"
assert Seq_Linear([1,2,3]) == "Linear Sequence"
assert Seq_Linear([1,5,2]) == "Non Linear Sequence"
```
候选记录 0：
```python
def Seq_Linear(seq_nums):
    for i in range(len(seq_nums)-1):
        if seq_nums[i+1] - seq_nums[i] != seq_nums[1] - seq_nums[0]:
            return False
    return True
```
候选记录 1：
```python
def Seq_Linear(seq_nums):
    # get the length of the sequence
    length = len(seq_nums)
    # loop over the sequence
    for i in range(length - 1):
        # check if the difference between two consecutive elements is the same
        if seq_nums[i+1] - seq_nums[i] != seq_nums[i+2] - seq_nums[i+1]:
            # if not, return False
            return False
    # if all differences are the same, return True
    return True
```
候选记录 2：
```python
def Seq_Linear(seq_nums):
    if len(seq_nums) < 2:
        return True
    diff = seq_nums[1] - seq_nums[0]
    for i in range(2, len(seq_nums)):
        if seq_nums[i] - seq_nums[i-1] != diff:
            return False
    return True
```
## mbpp_validation_561 — C
题面存在歧义，但三个候选都未构造参考要求的邻接映射：1配对相邻tuple，2将tuple变量覆盖内建后调用，3构造自配对；没有仅作类型/顺序转换就正确的证据，保守主类C，次类A。

题面：Write a function to assign with each element, its pair elements from other similar pairs in the given tuple.

参考答案：
```python
def assign_elements(test_list):
  res = dict()
  for key, val in test_list:
    res.setdefault(val, [])
    res.setdefault(key, []).append(val)
  return (res) 
```
测试：
```python
assert assign_elements([(5, 3), (7, 5), (2, 7), (3, 8), (8, 4)] ) == {3: [8], 5: [3], 7: [5], 2: [7], 8: [4], 4: []}
assert assign_elements([(6, 4), (9, 4), (3, 8), (4, 9), (9, 5)] ) == {4: [9], 6: [4], 9: [4, 5], 8: [], 3: [8], 5: []}
assert assign_elements([(6, 2), (6, 8), (4, 9), (4, 9), (3, 7)] ) == {2: [], 6: [2, 8], 8: [], 9: [], 4: [9, 9], 7: [], 3: [7]}
```
候选记录 0：
```python
def assign_elements(test_list):
    return [(x, y) for x, y in zip(test_list, test_list[1:])]
```
候选记录 1：
```python
def assign_elements(test_list):
    """This function takes in a list of tuples and returns a new list of tuples 
    with each element assigned its corresponding element from other similar pairs"""
    result = []
    for tuple in test_list:
        pair = []
        for i in range(0, len(tuple), 2):
            pair.append(tuple[i])
            pair.append(tuple[i+1])
        result.append(tuple(pair))
    return result
```
候选记录 2：
```python
def assign_elements(test_list):
    output_list = []
    for i in range(len(test_list)):
        pair = test_list[i % len(test_list)]
        output_list.append((test_list[i], pair))
    return output_list
```
## mbpp_validation_570 — A
题面remove words from list of strings未说明保留每个句子槽位；候选1/3删除整条命中字符串，2删除字符；标准逐句删词并保留空串，存在操作粒度/输出形状约定。

题面：Write a function to remove words from a given list of strings containing a character or string.

参考答案：
```python
def remove_words(list1, charlist):
    new_list = []
    for line in list1:
        new_words = ' '.join([word for word in line.split() if not any([phrase in word for phrase in charlist])])
        new_list.append(new_words)
    return new_list
```
测试：
```python
assert remove_words(['Red color', 'Orange#', 'Green', 'Orange @', "White"],['#', 'color', '@'])==['Red', '', 'Green', 'Orange', 'White']
assert remove_words(['Red &', 'Orange+', 'Green', 'Orange @', 'White'],['&', '+', '@'])==['Red', '', 'Green', 'Orange', 'White']
assert remove_words(['Red &', 'Orange+', 'Green', 'Orange @', 'White'],['@'])==['Red &', 'Orange+', 'Green', 'Orange', 'White']
```
候选记录 0：
```python
def remove_words(list1, charlist):
    return [word for word in list1 if not any(char in word for char in charlist)]
```
候选记录 2：
```python
def remove_words(list1, charlist):
    """
    Remove words from a given list of strings containing a character or string.
    
    Parameters:
        list1 (list): A list of strings.
        charlist (str or list): A character or a list of characters to remove.
    
    Returns:
        list: A list of strings with the specified characters removed.
    """
    import re
    if isinstance(charlist, str):
        charlist = [charlist]
    return [re.sub("|".join(charlist), "", word) for word in list1]
```
候选记录 5：
```python
def remove_words(list1, charlist):
    result = []
    for word in list1:
        flag = True
        for char in charlist:
            if char in word:
                flag = False
        if flag:
            result.append(word)
    return result
```
## mbpp_validation_571 — C
候选1从小端贪心不保证全局最大，2只找一个最佳pair不求多对之和，3复用相邻元素且用<=K；均违反disjoint maximum目标。题面还未写清差值<K条件，记次类A。

题面：Write a function to find maximum possible sum of disjoint pairs for the given array of integers and a number k.

参考答案：
```python
def max_sum_pair_diff_lessthan_K(arr, N, K): 
	arr.sort() 
	dp = [0] * N 
	dp[0] = 0
	for i in range(1, N): 
		dp[i] = dp[i-1] 
		if (arr[i] - arr[i-1] < K): 
			if (i >= 2): 
				dp[i] = max(dp[i], dp[i-2] + arr[i] + arr[i-1]); 
			else: 
				dp[i] = max(dp[i], arr[i] + arr[i-1]); 
	return dp[N - 1]
```
测试：
```python
assert max_sum_pair_diff_lessthan_K([3, 5, 10, 15, 17, 12, 9], 7, 4) == 62
assert max_sum_pair_diff_lessthan_K([5, 15, 10, 300], 4, 12) == 25
assert max_sum_pair_diff_lessthan_K([1, 2, 3, 4, 5, 6], 6, 6) == 21
```
候选记录 0：
```python
def max_sum_pair_diff_lessthan_K(arr, N, K):
    arr.sort()
    max_sum = 0
    i = 0
    j = 1
    while j < N:
        if arr[j] - arr[i] < K:
            max_sum += arr[j] + arr[i]
            i += 2
            j += 2
        else:
            j += 1
    return max_sum
```
候选记录 1：
```python
def max_sum_pair_diff_lessthan_K(arr, N, K):
    max_sum = 0
    arr.sort()
    for i in range(N-1):
        for j in range(i+1, N):
            if abs(arr[i] - arr[j]) < K:
                max_sum = max(max_sum, arr[i] + arr[j])
    return max_sum
```
候选记录 3：
```python
def max_sum_pair_diff_lessthan_K(arr, N, K):
    max_sum = 0
    arr.sort()
    i, j = 0, 1
    while j < N:
        if arr[j] - arr[i] <= K:
            max_sum += arr[j] + arr[i]
            i += 1
            j += 1
        else:
            i += 1
    return max_sum
```
## mbpp_validation_574 — A
三个候选为正确圆柱表面积公式，但用math.pi或3.14159；测试固定3.1415并要求精确浮点相等。算法公式对，精度常量约定未明。

题面：Write a function to find the surface area of a cylinder.

参考答案：
```python
def surfacearea_cylinder(r,h):
  surfacearea=((2*3.1415*r*r) +(2*3.1415*r*h))
  return surfacearea
```
测试：
```python
assert surfacearea_cylinder(10,5)==942.45
assert surfacearea_cylinder(4,5)==226.18800000000002
assert surfacearea_cylinder(4,10)==351.848
```
候选记录 0：
```python
import math

def surfacearea_cylinder(r, h):
    return 2 * math.pi * r * (r + h)
```
候选记录 1：
```python
def surfacearea_cylinder(r, h):
    return 2 * 3.14159 * r * (r + h)
```
候选记录 2：
```python
import math

def surfacearea_cylinder(r, h):
    base_area = math.pi * r**2
    lateral_area = 2 * math.pi * r * h
    total_area = 2 * base_area + lateral_area
    return total_area
```
## mbpp_validation_580 — A
三个候选提取所有偶数并展平，标准要求保留嵌套tuple结构；题面未明确是否保结构。不是单纯list/tuple互换，宽松类型不一定恢复。

题面：Write a function to extract the even elements in the nested mixed tuple.

参考答案：
```python
def even_ele(test_tuple, even_fnc): 
	res = tuple() 
	for ele in test_tuple: 
		if isinstance(ele, tuple): 
			res += (even_ele(ele, even_fnc), ) 
		elif even_fnc(ele): 
			res += (ele, ) 
	return res 
def extract_even(test_tuple):
  res = even_ele(test_tuple, lambda x: x % 2 == 0)
  return (res) 
```
测试：
```python
assert extract_even((4, 5, (7, 6, (2, 4)), 6, 8)) == (4, (6, (2, 4)), 6, 8)
assert extract_even((5, 6, (8, 7, (4, 8)), 7, 9)) == (6, (8, (4, 8)))
assert extract_even((5, 6, (9, 8, (4, 6)), 8, 10)) == (6, (8, (4, 6)), 8, 10)
```
候选记录 0：
```python
def extract_even(test_tuple):
    even_elements = []
    for element in test_tuple:
        if isinstance(element, tuple):
            even_elements.extend(extract_even(element))
        elif isinstance(element, int) and element % 2 == 0:
            even_elements.append(element)
    return even_elements
```
候选记录 1：
```python
def extract_even(test_tuple):
    even_list = []
    for item in test_tuple:
        if isinstance(item, tuple):
            even_list.extend(extract_even(item))
        elif isinstance(item, int) and item % 2 == 0:
            even_list.append(item)
    return even_list
```
候选记录 3：
```python
def extract_even(test_tuple):
    def is_even(x):
        return x % 2 == 0
    def flatten(t):
        if isinstance(t, tuple):
            return sum(map(flatten, t), [])
        else:
            return [t]
    flattened_list = flatten(test_tuple)
    return [x for x in flattened_list if is_even(x)]
```
## mbpp_validation_590 — D
题面要求极坐标转直角坐标，参考却先把(x,y)当直角坐标求polar，并额外返回固定rect(2,pi)。候选2实际做r*cos(theta),r*sin(theta)，符合题面却被测试否决；候选1/3做反向转换。

题面：Write a function to convert polar coordinates to rectangular coordinates.

参考答案：
```python
import cmath
def polar_rect(x,y):
 cn = complex(x,y)
 cn=cmath.polar(cn)
 cn1 = cmath.rect(2, cmath.pi)
 return (cn,cn1)
```
测试：
```python
assert polar_rect(3,4)==((5.0, 0.9272952180016122), (-2+2.4492935982947064e-16j))
assert polar_rect(4,7)==((8.06225774829855, 1.0516502125483738), (-2+2.4492935982947064e-16j))
assert polar_rect(15,17)==((22.67156809750927, 0.8478169733934057), (-2+2.4492935982947064e-16j))
```
候选记录 0：
```python
import math

def polar_rect(x, y):
    r = math.sqrt(x**2 + y**2)
    theta = math.atan2(y, x)
    return (r, theta)
```
候选记录 1：
```python
import math

def polar_rect(r, theta):
    x = r * math.cos(theta)
    y = r * math.sin(theta)
    return (x, y)
```
候选记录 2：
```python
import math

def polar_rect(x, y):
    r = math.sqrt(x**2 + y**2)
    theta = math.atan2(y, x)
    return r, theta
```
## mbpp_validation_595 — C
候选1只数mismatch//2，缺少不可行条件；候选2/3直接返回mismatch，不是交换数。给定111到110不能靠交换改变字符计数；候选返回整数而非Not Possible是算法可行性错误。参考对偶数mismatch一概可行也有未覆盖缺陷，次类D。

题面：Write a python function to count minimum number of swaps required to convert one binary string to another.

参考答案：
```python
def min_Swaps(str1,str2) : 
    count = 0
    for i in range(len(str1)) :  
        if str1[i] != str2[i] : 
            count += 1
    if count % 2 == 0 : 
        return (count // 2) 
    else : 
        return ("Not Possible") 
```
测试：
```python
assert min_Swaps("1101","1110") == 1
assert min_Swaps("111","000") == "Not Possible"
assert min_Swaps("111","110") == "Not Possible"
```
候选记录 0：
```python
def min_Swaps(str1, str2):
    count = 0
    for i in range(len(str1)):
        if str1[i] != str2[i]:
            count += 1
    return count // 2
```
候选记录 1：
```python
def min_Swaps(str1, str2):
    # Find the length of the strings
    length = len(str1)
    # Initialize the count of swaps to 0
    count = 0
    # Iterate over the strings
    for i in range(length):
        # If the characters are different, then we need to swap
        if str1[i] != str2[i]:
            count += 1
    # Return the count of swaps
    return count
```
候选记录 2：
```python
def min_Swaps(str1, str2):
    count = 0
    for i in range(len(str1)):
        if str1[i] != str2[i]:
            count += 1
    return count
```
## mbpp_validation_596 — A
size题意未说明内存字节，候选1/2用len理解元素个数，3累加元素长度；测试要求sys.getsizeof对象内存大小，属于度量定义不清。

题面：Write a function to find the size of the given tuple.

参考答案：
```python
import sys 
def tuple_size(tuple_list):
  return (sys.getsizeof(tuple_list)) 
```
测试：
```python
assert tuple_size(("A", 1, "B", 2, "C", 3) ) == sys.getsizeof(("A", 1, "B", 2, "C", 3))
assert tuple_size((1, "Raju", 2, "Nikhil", 3, "Deepanshu") ) == sys.getsizeof((1, "Raju", 2, "Nikhil", 3, "Deepanshu"))
assert tuple_size(((1, "Lion"), ( 2, "Tiger"), (3, "Fox"), (4, "Wolf"))  ) == sys.getsizeof(((1, "Lion"), ( 2, "Tiger"), (3, "Fox"), (4, "Wolf")))
```
候选记录 0：
```python
def tuple_size(tuple_list):
    return len(tuple_list)
```
候选记录 1：
```python
def tuple_size(tuple_list):
    return len(tuple_list)


```
候选记录 2：
```python
def tuple_size(tuple_list):
    return sum(len(item) for item in tuple_list)
```
## mbpp_train_812 — A
题面写小写road/rd.，三个候选匹配小写；测试仅给Title Case Road并要求Rd.。这3个候选败在未说明的大小写约定。

题面：Write a function to abbreviate 'road' as 'rd.' in a given string.

参考答案：
```python
import re
def road_rd(street):
  return (re.sub('Road$', 'Rd.', street))
```
测试：
```python
assert road_rd("ravipadu Road")==('ravipadu Rd.')
assert road_rd("palnadu Road")==('palnadu Rd.')
assert road_rd("eshwar enclave Road")==('eshwar enclave Rd.')
```
候选记录 0：
```python
def road_rd(street):
    return street.replace(" road ", " rd. ")
```
候选记录 1：
```python
def road_rd(street):
    return street.replace('road', 'rd.')
```
候选记录 2：
```python
import re

def road_rd(street):
    return re.sub(r'road$', 'rd.', street)
```
## mbpp_train_737 — A
候选1/3正确判断元音开头但返回bool，测试要Valid/Invalid字符串；候选2另漏大写元音。主类A，不意味着三个算法都无问题。

题面：Write a function to check whether the given string is starting with a vowel or not using regex.

参考答案：
```python
import re 
regex = '^[aeiouAEIOU][A-Za-z0-9_]*'
def check_str(string): 
	if(re.search(regex, string)): 
		return ("Valid") 
	else: 
		return ("Invalid") 
```
测试：
```python
assert check_str("annie") == 'Valid'
assert check_str("dawood") == 'Invalid'
assert check_str("Else") == 'Valid'
```
候选记录 0：
```python
import re

def check_str(string):
    pattern = '^[aeiouAEIOU]'
    if re.match(pattern, string):
        return True
    else:
        return False
```
候选记录 1：
```python
import re

def check_str(string):
    if re.match('^[aeiou]', string):
        return True
    else:
        return False
```
候选记录 2：
```python
import re

def check_str(string):
    regex = re.compile('^[aeiouAEIOU]')
    match = regex.search(string)
    if match:
        return True
    else:
        return False
```
## mbpp_train_951 — C
三个候选返回全局最大/相等检查，未逐位置逐坐标取max，候选1甚至访问二元tuple的[2]；不是仅换容器或顺序即可正确。

题面：Write a function to find the maximum of similar indices in two lists of tuples.

参考答案：
```python
def max_similar_indices(test_list1, test_list2):
  res = [(max(x[0], y[0]), max(x[1], y[1]))
   for x, y in zip(test_list1, test_list2)]
  return (res) 
```
测试：
```python
assert max_similar_indices([(2, 4), (6, 7), (5, 1)],[(5, 4), (8, 10), (8, 14)]) == [(5, 4), (8, 10), (8, 14)]
assert max_similar_indices([(3, 5), (7, 8), (6, 2)],[(6, 5), (9, 11), (9, 15)]) == [(6, 5), (9, 11), (9, 15)]
assert max_similar_indices([(4, 6), (8, 9), (7, 3)],[(7, 6), (10, 12), (10, 16)]) == [(7, 6), (10, 12), (10, 16)]
```
候选记录 0：
```python
def max_similar_indices(test_list1, test_list2):
    max_value = float('-inf')
    for i in range(len(test_list1)):
        if test_list1[i][0] == test_list2[i][0] and test_list1[i][1] == test_list2[i][1]:
            max_value = max(max_value, test_list1[i][2], test_list2[i][2])
    return max_value
```
候选记录 1：
```python
def max_similar_indices(test_list1, test_list2):
    max_num = float('-inf')
    for tup1, tup2 in zip(test_list1, test_list2):
        max_num = max(max_num, max(tup1), max(tup2))
    return max_num
```
候选记录 2：
```python
def max_similar_indices(test_list1, test_list2):
    max_value = 0
    for i in range(len(test_list1)):
        if test_list1[i][0] > test_list2[i][0]:
            max_value = max(max_value, test_list1[i][0])
        else:
            max_value = max(max_value, test_list2[i][0])
    return max_value
```
## mbpp_train_878 — A
K在题面contains only k elements中像元素数量，实际参数为允许值集合；归档8个候选都是len(tuple)==K，同一个唯一代码。抽查3条记录虽重复，但不能伪造不同答案。

题面：Write a function to check if the given tuple contains only k elements.

参考答案：
```python
def check_tuples(test_tuple, K):
  res = all(ele in K for ele in test_tuple)
  return (res) 
```
测试：
```python
assert check_tuples((3, 5, 6, 5, 3, 6),[3, 6, 5]) == True
assert check_tuples((4, 5, 6, 4, 6, 5),[4, 5, 6]) == True
assert check_tuples((9, 8, 7, 6, 8, 9),[9, 8, 1]) == False
```
候选记录 0：
```python
def check_tuples(test_tuple, K):
    return len(test_tuple) == K
```
候选记录 1：
```python
def check_tuples(test_tuple, K):
    return len(test_tuple) == K
```
候选记录 2：
```python
def check_tuples(test_tuple, K):
    return len(test_tuple) == K
```
## mbpp_train_690 — A
三个候选都把相邻pair乘积继续累乘成一个数；测试要每一相邻pair的乘积列表。题面未写return a list，存在聚合/逐项输出约定，仍不是纯类型转换。

题面：Write a function to multiply consecutive numbers of a given list.

参考答案：
```python
def mul_consecutive_nums(nums):
    result = [b*a for a, b in zip(nums[:-1], nums[1:])]
    return result
```
测试：
```python
assert mul_consecutive_nums([1, 1, 3, 4, 4, 5, 6, 7])==[1, 3, 12, 16, 20, 30, 42]
assert mul_consecutive_nums([4, 5, 8, 9, 6, 10])==[20, 40, 72, 54, 60]
assert mul_consecutive_nums([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])==[2, 6, 12, 20, 30, 42, 56, 72, 90]
```
候选记录 0：
```python
def mul_consecutive_nums(nums):
    product = 1
    for i in range(len(nums)-1):
        product *= nums[i] * nums[i+1]
    return product
```
候选记录 1：
```python
def mul_consecutive_nums(nums):
    result = 1
    for i in range(1, len(nums)):
        result *= nums[i] * nums[i-1]
    return result
```
候选记录 2：
```python
def mul_consecutive_nums(nums):
    """Multiply consecutive numbers of a given list."""
    product = 1
    for i in range(len(nums)-1):
        product *= nums[i] * nums[i+1]
    return product
```
## mbpp_train_787 — A
候选1/2检测abbb返回bool，测试要求Found a match!/Not matched!消息；候选3另允许a与bbb间插入任意字符并仅从头匹配，是C类附加错误。

题面：Write a function that matches a string that has an a followed by three 'b'.

参考答案：
```python
import re
def text_match_three(text):
        patterns = 'ab{3}?'
        if re.search(patterns,  text):
                return 'Found a match!'
        else:
                return('Not matched!')
```
测试：
```python
assert text_match_three("ac")==('Not matched!')
assert text_match_three("dc")==('Not matched!')
assert text_match_three("abbbba")==('Found a match!')
```
候选记录 0：
```python
def text_match_three(text):
    import re
    return bool(re.search("abbb", text))
```
候选记录 1：
```python
import re

def text_match_three(text):
    pattern = r'ab{3}'
    if re.search(pattern, text):
        return True
    else:
        return False
```
候选记录 2：
```python
def text_match_three(text):
    import re
    pattern = r"a.*?b{3}"
    return bool(re.match(pattern, text))
```
## mbpp_train_766 — A
三个候选均用yield输出正确连续pair，但测试要求物化list。生成器在当前返回序列化中不支持；它不是list/tuple互换可恢复，需独立标为迭代器协议。

题面：Write a function to iterate over all pairs of consecutive items in a given list.

参考答案：
```python
def pair_wise(l1):
    temp = []
    for i in range(len(l1) - 1):
        current_element, next_element = l1[i], l1[i + 1]
        x = (current_element, next_element)
        temp.append(x)
    return temp
```
测试：
```python
assert pair_wise([1,1,2,3,3,4,4,5])==[(1, 1), (1, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5)]
assert pair_wise([1,5,7,9,10])==[(1, 5), (5, 7), (7, 9), (9, 10)]
assert pair_wise([1,2,3,4,5,6,7,8,9,10])==[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
```
候选记录 0：
```python
def pair_wise(l1):
    for i in range(len(l1)-1):
        yield l1[i], l1[i+1]
```
候选记录 1：
```python
def pair_wise(l1):
    for i in range(len(l1)-1):
        yield (l1[i], l1[i+1])
```
候选记录 6：
```python
def pair_wise(l1):
    for i in range(len(l1) - 1):
        yield (l1[i], l1[i + 1])
```
## mbpp_train_949 — C
候选1用tuple字符串长度含括号逗号空格，2对tuple字符串逐字符int转换会报错，3按sum的位数而非各元素位数和排序；真实key错误。参考强制str(list)为次类A。

题面：Write a function to sort the given tuple list basis the total digits in tuple.

参考答案：
```python
def count_digs(tup):
  return sum([len(str(ele)) for ele in tup ]) 
def sort_list(test_list):
  test_list.sort(key = count_digs)
  return (str(test_list))
```
测试：
```python
assert sort_list([(3, 4, 6, 723), (1, 2), (12345,), (134, 234, 34)] ) == '[(1, 2), (12345,), (3, 4, 6, 723), (134, 234, 34)]'
assert sort_list([(3, 4, 8), (1, 2), (1234335,), (1345, 234, 334)] ) == '[(1, 2), (3, 4, 8), (1234335,), (1345, 234, 334)]'
assert sort_list([(34, 4, 61, 723), (1, 2), (145,), (134, 23)] ) == '[(1, 2), (145,), (134, 23), (34, 4, 61, 723)]'
```
候选记录 0：
```python
def sort_list(test_list):
    return sorted(test_list, key=lambda x: len(str(x)))
```
候选记录 2：
```python
def sort_list(test_list):
    return sorted(test_list, key=lambda x: sum(map(int, str(x))))
```
候选记录 3：
```python
def sort_list(test_list):
    return sorted(test_list, key=lambda x: len(str(sum(x))))
```
## mbpp_train_859 — A
sublists可理解为连续子数组，测试却枚举幂集subsets并规定顺序。候选1/3只列连续片段；候选2枚举全部子集但顺序不同，忽略外层顺序可恢复它；该题允许的顺序应写入规格。

题面：Write a function to generate all sublists of a given list.

参考答案：
```python
from itertools import combinations
def sub_lists(my_list):
	subs = []
	for i in range(0, len(my_list)+1):
	  temp = [list(x) for x in combinations(my_list, i)]
	  if len(temp)>0:
	    subs.extend(temp)
	return subs
```
测试：
```python
assert sub_lists([10, 20, 30, 40])==[[], [10], [20], [30], [40], [10, 20], [10, 30], [10, 40], [20, 30], [20, 40], [30, 40], [10, 20, 30], [10, 20, 40], [10, 30, 40], [20, 30, 40], [10, 20, 30, 40]]
assert sub_lists(['X', 'Y', 'Z'])==[[], ['X'], ['Y'], ['Z'], ['X', 'Y'], ['X', 'Z'], ['Y', 'Z'], ['X', 'Y', 'Z']]
assert sub_lists([1,2,3])==[[],[1],[2],[3],[1,2],[1,3],[2,3],[1,2,3]]
```
候选记录 0：
```python
def sub_lists(my_list):
    subs = [[]]
    for i in range(len(my_list) + 1):
        for j in range(i):
            subs.append(my_list[j:i])
    return subs
```
候选记录 1：
```python
def sub_lists(my_list):
    subsets = [[]]
    for i in range(len(my_list)):
        for j in range(len(subsets)):
            subsets.append(subsets[j]+[my_list[i]])
    return subsets
```
候选记录 2：
```python
def sub_lists(my_list):
    subs = [[]]
    for i in range(len(my_list)):
        for j in range(i+1, len(my_list)+1):
            subs.append(my_list[i:j])
    return subs
```
