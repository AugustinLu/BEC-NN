#!/bin/sh

if (test $1 = 1) then
  cp pair_bpnn_torch.cpp ..
  cp pair_bpnn_torch.h ..
elif (test $1 = 0) then
  rm -f ../pair_bpnn_torch.cpp
  rm -f ../pair_bpnn_torch.h
fi
