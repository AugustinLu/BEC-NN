#!/bin/sh

action=$1
path=$2

if (test $action = 1) then
  cp pair_bpnn_torch.cpp $path
  cp pair_bpnn_torch.h $path
elif (test $action = 0) then
  rm -f $path/pair_bpnn_torch.cpp
  rm -f $path/pair_bpnn_torch.h
fi
